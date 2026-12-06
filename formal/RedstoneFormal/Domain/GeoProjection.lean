import RedstoneFormal.Domain.GeoNetwork
import RedstoneFormal.Domain.BlockBound
import RedstoneFormal.DefaultMode

/-!
# Every layout projects to a class network (track G0, `docs/class_network_projection.md`)

The class-network bound (`class_bound.rs`, `docs/fast_optimal_xor.md` 4절) rests on
the claim that every solution projects to a model of `encode_network` whose cost is
at most its block count. This file proves it on the physical semantics S0.

**Projection.** Fix one settled state `sel k` per case `k < N`. A cell's class is the
mask of the cases in which it shows power (`onSt`: a block is powered, dust has a
positive level, a torch, repeater or lever is lit); a block's strong mask is the
mask of `strongPowered`. `nodeOf` maps a block to `S (class) (strong)`, and dust,
torches and repeaters of non-zero class to `D`, `T`, `R`. A node's rank is the key
of its least-key cell (its *representative*), with

  `key c = stage c * (K + 1) + (if c is dust or a block then 1 + ρ c else 0)`.

`stage` is a `GateAcyclic` stage (`DefaultMode.lean`, equivalent to the timing rules
and to Rust's `gate_cycle_check` requirement); `ρ` orders dust and blocks that share
a stage (`WireRanked`).

**Theorem (`phys_projects_to_network`).** For a finite world with `Support`, a
`GateAcyclic` stage, levers with distinct functions, outputs on dust, repeaters or
torches showing non-zero masks, and the two wire hypotheses below, the projection is
a `ClassNet` (merged or default mode) and `levers + cost ≤ blocks`.

**Hypotheses that are not physics** (they are restrictions of Φ; see the doc):

* `DustUniform`: dust cells joined by a dust-to-dust relation show the same mask.
  Physical dust loses strength over distance, so a long wire can carry different
  masks; Φ (both modes) gives every wire one class.
* `WireRanked`: every lit dust cell has a driver of its wire (a torch, lever,
  repeater, or a strongly powered block, next to some dust cell of the same wire)
  that delivers in that case, and every block powered only weakly has a lit dust
  feeding it; drivers that are blocks and the weak dust come earlier in `ρ`. In
  default mode the driver delivers exactly the dust's mask. Φ's per-cell `Rank` with
  rule "정당화" gives this; physics alone does not (a block that drives a wire in one
  case and is powered by it in another has no consistent `ρ`).

Without the default-mode clause of `WireRanked` the statement is false: the 8-block
NAND of `docs/block_lower_bound.md` is a physical layout and the default-mode class
bound of NAND2 is 9.
-/

namespace RedstoneFormal.Domain.Proj

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.Net Classical

/-! ## Classes and nodes of cells -/

/-- What cell `c` shows in state `st`. -/
def onSt (w : World) (st : State) (c : Pos) : Bool :=
  match w c with
  | .solid => blockPowered w st c
  | .dust => decide (st.level c > 0)
  | .air => false
  | .torch _ => st.lit c
  | .repeater _ => st.lit c
  | .switch _ => st.lit c

section Defs

variable (w : World) (sel : Nat → State) (N : Nat)

/-- The class of cell `c`: the mask of the cases where it shows power. -/
def cls (c : Pos) : Nat := toMask (fun k => onSt w (sel k) c) N

/-- The strong mask of a block. -/
def smask (c : Pos) : Nat := toMask (fun k => strongPowered w (sel k) c) N

/-- The node a cell realizes (none for air, levers and dead wires/torches). -/
def nodeOf (c : Pos) : Option Node :=
  match w c with
  | .solid => some (.S (cls w sel N c) (smask w sel N c))
  | .dust => if cls w sel N c = 0 then none else some (.D (cls w sel N c))
  | .torch _ => if cls w sel N c = 0 then none else some (.T (cls w sel N c))
  | .repeater _ => if cls w sel N c = 0 then none else some (.R (cls w sel N c))
  | _ => none

end Defs

/-- Dust and blocks (ordered by `ρ` inside a stage). -/
def isWire : Block → Bool
  | .dust => true
  | .solid => true
  | _ => false

/-- The cell key: stage first, gates before dust and blocks, then `ρ`. -/
def key (w : World) (stage ρ : Pos → Nat) (K : Nat) (c : Pos) : Nat :=
  stage c * (K + 1) + (if isWire (w c) then 1 + ρ c else 0)

/-- The cell a repeater outputs into. -/
def front (w : World) (r : Pos) : Pos :=
  match w r with
  | .repeater d => r.step4 d.opposite
  | _ => r

/-- The block a lever hangs on. -/
def hangOn (w : World) (l : Pos) : Pos :=
  match w l with
  | .switch a => l.step a.dir
  | _ => l

/-- Reflexive-transitive closure of the dust-to-dust relation (one wire). -/
inductive DustConn (w : World) : Pos → Pos → Prop
  | refl (c : Pos) : DustConn w c c
  | step {a b c : Pos} : feeds w a b .dust .dust = true → DustConn w b c → DustConn w a c

/-! ## The hypotheses that are not physics -/

/-- Dust joined by a dust-to-dust relation shows the same mask (Φ's one class per wire). -/
def DustUniform (w : World) (sel : Nat → State) (N : Nat) : Prop :=
  ∀ a b k, feeds w a b .dust .dust = true → k < N → onSt w (sel k) a = onSt w (sel k) b

/-- Φ's justification of dust and blocks, as an order `ρ < K` (see the module docstring). -/
structure WireRanked (w : World) (sel : Nat → State) (N : Nat) (ρ : Pos → Nat) (K : Nat)
    (merged : Bool) : Prop where
  bound : ∀ c, ρ c < K
  dust : ∀ c k, w c = .dust → k < N → 0 < (sel k).level c →
    ∃ σ c' f, DustConn w c c' ∧ f ≠ .dust ∧ feeds w σ c' f .dust = true ∧
      physDelivers w (sel k) σ f .dust = true ∧ (f = .solid → ρ σ < ρ c) ∧
      (merged = false → ∀ j, j < N → physDelivers w (sel j) σ f .dust = onSt w (sel j) c)
  weak : ∀ b k, w b = .solid → k < N → blockPowered w (sel k) b = true →
    strongPowered w (sel k) b = false →
    ∃ e, feeds w e b .dust .solid = true ∧ 0 < (sel k).level e ∧ ρ e < ρ b

/-- Without dust both wire hypotheses hold (so they are not contradictory with the rest). -/
theorem dustUniform_of_no_dust {w : World} {sel : Nat → State} {N : Nat}
    (h : ∀ c, w c ≠ .dust) : DustUniform w sel N := by
  intro a b k hf _
  simp only [feeds, Bool.and_eq_true] at hf
  exact absurd (isDust_iff.1 hf.1.1) (h a)

theorem wireRanked_of_no_dust {w : World} {sel : Nat → State} {N : Nat} {merged : Bool}
    (h : ∀ c, w c ≠ .dust) : WireRanked w sel N (fun _ => 0) 1 merged where
  bound := fun _ => Nat.zero_lt_one
  dust := fun c _ hc => absurd hc (h c)
  weak := by
    intro b k hb _ hbp hst
    exfalso
    obtain ⟨s, f, hfeed, hdel⟩ := (blockPowered_iff hb).1 hbp
    cases f with
    | dust =>
      simp only [feeds, Bool.and_eq_true] at hfeed
      exact h s (isDust_iff.1 hfeed.1)
    | solid => simp [feeds] at hfeed
    | torch =>
      have := (strongPowered_iff hb).2 ⟨s, .torch, Or.inl rfl, hfeed, by simpa [physDelivers] using hdel⟩
      rw [hst] at this; cases this
    | repeater =>
      have := (strongPowered_iff hb).2
        ⟨s, .repeater, Or.inr (Or.inl rfl), hfeed, by simpa [physDelivers] using hdel⟩
      rw [hst] at this; cases this
    | switch =>
      have := (strongPowered_iff hb).2
        ⟨s, .switch, Or.inr (Or.inr rfl), hfeed, by simpa [physDelivers] using hdel⟩
      rw [hst] at this; cases this

/-! ## Keys -/

section Keys

variable {w : World} {stage ρ : Pos → Nat} {K : Nat}

theorem key_le_top (hρ : ∀ c, ρ c < K) (a : Pos) :
    key w stage ρ K a ≤ stage a * (K + 1) + K := by
  unfold key
  have := hρ a
  split <;> omega

theorem key_lt_of_stage (hρ : ∀ c, ρ c < K) {a b : Pos} (h : stage a < stage b) :
    key w stage ρ K a < key w stage ρ K b := by
  have h1 := key_le_top (w := w) (stage := stage) hρ a
  have h2 : (stage a + 1) * (K + 1) ≤ stage b * (K + 1) := Nat.mul_le_mul_right _ h
  have h3 : stage b * (K + 1) ≤ key w stage ρ K b := by unfold key; omega
  rw [Nat.succ_mul] at h2
  omega

theorem key_lt_gate_wire {a b : Pos} (h : stage a ≤ stage b) (ha : isWire (w a) = false)
    (hb : isWire (w b) = true) : key w stage ρ K a < key w stage ρ K b := by
  have h2 : stage a * (K + 1) ≤ stage b * (K + 1) := Nat.mul_le_mul_right _ h
  unfold key
  rw [ha, hb]
  simp only [Bool.false_eq_true, ite_false, ite_true]
  omega

theorem key_lt_wire (hρ : ∀ c, ρ c < K) {a b : Pos} (h : stage a ≤ stage b)
    (ha : isWire (w a) = true) (hb : isWire (w b) = true) (hr : ρ a < ρ b) :
    key w stage ρ K a < key w stage ρ K b := by
  rcases Nat.lt_or_eq_of_le h with h | h
  · exact key_lt_of_stage hρ h
  · unfold key
    rw [ha, hb, h]
    simp only [ite_true]
    omega

theorem key_pos_wire {b : Pos} (hb : isWire (w b) = true) : 0 < key w stage ρ K b := by
  unfold key
  rw [hb]
  simp only [ite_true]
  omega

end Keys

/-! ## Local physics -/

section Local

variable {w : World}

theorem onSt_dust {st : State} {c : Pos} (h : w c = .dust) :
    onSt w st c = decide (st.level c > 0) := by simp [onSt, h]

theorem onSt_solid {st : State} {c : Pos} (h : w c = .solid) :
    onSt w st c = blockPowered w st c := by simp [onSt, h]

theorem onSt_torch {st : State} {c : Pos} {a : Attach} (h : w c = .torch a) :
    onSt w st c = st.lit c := by simp [onSt, h]

theorem onSt_repeater {st : State} {c : Pos} {d : Dir4} (h : w c = .repeater d) :
    onSt w st c = st.lit c := by simp [onSt, h]

theorem onSt_switch {st : State} {c : Pos} {a : Attach} (h : w c = .switch a) :
    onSt w st c = st.lit c := by simp [onSt, h]

theorem cls_testBit {sel : Nat → State} {N : Nat} {c : Pos} {k : Nat} (hk : k < N) :
    (cls w sel N c).testBit k = onSt w (sel k) c := by
  simp [cls, testBit_toMask, hk]

theorem smask_testBit {sel : Nat → State} {N : Nat} {c : Pos} {k : Nat} (hk : k < N) :
    (smask w sel N c).testBit k = strongPowered w (sel k) c := by
  simp [smask, testBit_toMask, hk]

theorem testBit_lt_of_toMask {φ : Nat → Bool} {N k : Nat} (h : (toMask φ N).testBit k = true) :
    k < N ∧ φ k = true := by
  simp only [testBit_toMask, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h

theorem cls_testBit_lt {sel : Nat → State} {N : Nat} {c : Pos} {k : Nat}
    (h : (cls w sel N c).testBit k = true) : k < N ∧ onSt w (sel k) c = true :=
  testBit_lt_of_toMask h

/-- A non-zero class is on in some case. -/
theorem exists_on_of_cls_ne {sel : Nat → State} {N : Nat} {c : Pos} (h : cls w sel N c ≠ 0) :
    ∃ k, k < N ∧ onSt w (sel k) c = true := by
  obtain ⟨k, hk⟩ := Nat.exists_testBit_of_ne_zero h
  exact ⟨k, cls_testBit_lt hk⟩

theorem cls_eq_of {sel : Nat → State} {N : Nat} {a b : Pos}
    (h : ∀ k, k < N → onSt w (sel k) a = onSt w (sel k) b) : cls w sel N a = cls w sel N b :=
  toMask_congr h

/-- Dust-to-dust relations are symmetric. -/
theorem feeds_dust_symm {a b : Pos} (h : feeds w a b .dust .dust = true) :
    feeds w b a .dust .dust = true := by
  simp only [feeds, Bool.and_eq_true, List.any_eq_true, Bool.or_eq_true, beq_pos,
    Bool.not_eq_true'] at h ⊢
  obtain ⟨⟨ha, hb⟩, d, -, h⟩ := h
  refine ⟨⟨hb, ha⟩, ?_⟩
  rcases h with (h | h) | h
  · exact ⟨d.opposite, mem_Dir4_all _, Or.inl (Or.inl (step4_back h))⟩
  · exact ⟨d, mem_Dir4_all _, Or.inr h⟩
  · exact ⟨d, mem_Dir4_all _, Or.inl (Or.inr h)⟩

theorem dustConn_stage {stage : Pos → Nat} (hF : FeedsStaged w stage) {a b : Pos}
    (h : DustConn w a b) : stage a = stage b := by
  induction h with
  | refl => rfl
  | step hf _ ih =>
    have h1 := (hF _ _ _ _ hf).1
    have h2 := (hF _ _ _ _ (feeds_dust_symm hf)).1
    omega

theorem dustConn_on {sel : Nat → State} {N : Nat} (hU : DustUniform w sel N) {a b : Pos}
    (h : DustConn w a b) : ∀ k, k < N → onSt w (sel k) a = onSt w (sel k) b := by
  induction h with
  | refl => intro _ _; rfl
  | step hf _ ih => intro k hk; rw [hU _ _ k hf hk, ih k hk]

theorem dustConn_isDust {a b : Pos} (ha : w a = .dust) (h : DustConn w a b) : w b = .dust := by
  induction h with
  | refl => exact ha
  | step hf _ ih =>
    apply ih
    simp only [feeds, Bool.and_eq_true] at hf
    exact isDust_iff.1 hf.1.2

/-- A non-dust feed into dust comes from a neighbour. -/
theorem feeds_dust_adj {σ c : Pos} {f : Source} (hf : f ≠ .dust)
    (h : feeds w σ c f .dust = true) : ∃ e, σ = c.step e := by
  cases f with
  | dust => exact absurd rfl hf
  | torch =>
    simp only [feeds, Bool.and_eq_true, List.any_eq_true, bne_iff_ne, ne_eq, beq_pos] at h
    obtain ⟨-, d, -, -, hd⟩ := h
    exact ⟨d.opposite, eq_step_iff.1 hd⟩
  | repeater =>
    simp only [feeds] at h
    split at h
    next d _ =>
      simp only [Bool.and_eq_true, beq_pos] at h
      exact ⟨_, eq_step_iff.1 h.1⟩
    next => simp at h
  | solid =>
    simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos] at h
    obtain ⟨-, d, -, hd⟩ := h
    exact ⟨d.opposite, eq_step_iff.1 hd⟩
  | switch =>
    simp only [feeds] at h
    split at h
    next a _ =>
      simp only [Bool.and_eq_true, List.any_eq_true, bne_iff_ne, ne_eq, beq_pos] at h
      obtain ⟨-, d, -, -, hd⟩ := h
      exact ⟨d.opposite, eq_step_iff.1 hd⟩
    next => simp at h

/-- A delivering non-dust feed drives dust to 15 in a settled state. -/
theorem dust_driven (hS : Support w) {st : State} {i : Pos → Bool} (hs : Settled w st i)
    {σ c : Pos} {f : Source} (hc : w c = .dust) (hf : f ≠ .dust)
    (hfeed : feeds w σ c f .dust = true) (hdel : physDelivers w st σ f .dust = true) :
    onSt w st c = true := by
  obtain ⟨e, rfl⟩ := feeds_dust_adj hf hfeed
  have hd : drivesDust w st c e = true := (drivesDust_iff hS hc e).2 ⟨f, hf, hfeed, hdel⟩
  have h := hs c
  simp only [cellSettled, hc, beq_iff_eq] at h
  have h15 : dustTarget w st c = 15 := by
    simp only [dustTarget]
    rw [if_pos (List.any_eq_true.2 ⟨e, mem_Dir6_all e, hd⟩)]
  rw [onSt_dust hc, h, h15]
  decide

/-- Dust feeding a block powers it whenever it is lit. -/
theorem block_of_dust {st : State} {e b : Pos} (hb : w b = .solid)
    (hfeed : feeds w e b .dust .solid = true) (he : 0 < st.level e) :
    blockPowered w st b = true :=
  (blockPowered_iff hb).2 ⟨e, .dust, hfeed, by simpa [physDelivers] using he⟩

/-- A feed into a repeater comes from its back cell. -/
theorem feeds_rep_src {s t : Pos} {f : Source} {d : Dir4} (ht : w t = .repeater d)
    (h : feeds w s t f .repeater = true) : s = t.step4 d := by
  cases f with
  | dust | torch | solid =>
    simp only [feeds, Bool.and_eq_true, List.any_eq_true, beq_pos, block_beq] at h
    obtain ⟨-, e, -, h1, h2⟩ := h
    exact repeater_back ht h1 h2
  | repeater =>
    simp only [feeds] at h
    split at h
    next e he =>
      simp only [Bool.and_eq_true, beq_pos, block_beq] at h
      rw [ht] at h
      have hde : d = e := by injection h.2
      subst hde
      have := step4_back h.1
      rw [Dir4.opposite_opposite] at this
      exact this
    next => simp at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a _ =>
      simp only [List.any_eq_true, Bool.and_eq_true, bne_iff_ne, ne_eq, beq_pos,
        block_beq] at h
      obtain ⟨e, -, ⟨-, h1⟩, h2⟩ := h
      exact repeater_back ht h1 h2
    next => simp at h

/-- What a source delivers to a repeater is what it shows. -/
theorem delivers_rep {st : State} {s t : Pos} {f : Source}
    (h : feeds w s t f .repeater = true) : physDelivers w st s f .repeater = onSt w st s := by
  cases f with
  | dust =>
    simp only [feeds, Bool.and_eq_true] at h
    rw [onSt_dust (isDust_iff.1 h.1)]; rfl
  | torch =>
    simp only [feeds, Bool.and_eq_true] at h
    obtain ⟨a, ha⟩ := isTorch_iff.1 h.1
    rw [onSt_torch ha]; rfl
  | solid =>
    simp only [feeds, Bool.and_eq_true] at h
    rw [onSt_solid (isSolid_iff.1 h.1)]; rfl
  | repeater =>
    simp only [feeds] at h
    split at h
    next e he => rw [onSt_repeater he]; rfl
    next => simp at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a ha => rw [onSt_switch ha]; rfl
    next => simp at h

/-- A repeater with one feeding source shows what that source shows, in every settled state. -/
theorem rep_on (hS : Support w) {st : State} {i : Pos → Bool} (hs : Settled w st i) {r s : Pos}
    {d : Dir4} {f : Source} (hr : w r = .repeater d) (hfeed : feeds w s r f .repeater = true) :
    onSt w st r = onSt w st s := by
  have hset := hs r
  simp only [cellSettled, hr, beq_iff_eq] at hset
  rw [onSt_repeater hr, hset]
  have hsrc := feeds_rep_src hr hfeed
  apply bool_eq_of_iff (repeaterInput_iff hS hr) Iff.rfl
  constructor
  · rintro ⟨s', f', hf', hd'⟩
    rw [delivers_rep hf'] at hd'
    rw [feeds_rep_src hr hf', ← hsrc] at hd'
    exact hd'
  · intro hon
    exact ⟨s, f, hfeed, by rw [delivers_rep hfeed]; exact hon⟩

/-- A torch shows the complement of its support. -/
theorem torch_on {st : State} {i : Pos → Bool} (hs : Settled w st i) {t : Pos} {a : Attach}
    (ht : w t = .torch a) (hb : w (t.step a.dir) = .solid) :
    onSt w st t = !onSt w st (t.step a.dir) := by
  have h := hs t
  simp only [cellSettled, ht, beq_iff_eq] at h
  rw [onSt_torch ht, onSt_solid hb, h]

/-- A lever shows its input. -/
theorem switch_on {st : State} {i : Pos → Bool} (hs : Settled w st i) {l : Pos} {a : Attach}
    (hl : w l = .switch a) : onSt w st l = i l := by
  have h := hs l
  simp only [cellSettled, hl, beq_iff_eq] at h
  rw [onSt_switch hl, h]

/-- A strong gate feed powers its block strongly whenever the gate is lit. -/
theorem strong_of_gate {st : State} {s b : Pos} {f : Source} (hb : w b = .solid)
    (hf : f = .torch ∨ f = .repeater ∨ f = .switch) (hfeed : feeds w s b f .solid = true)
    (hl : st.lit s = true) : strongPowered w st b = true :=
  (strongPowered_iff hb).2 ⟨s, f, hf, hfeed, hl⟩

theorem strong_le_block {st : State} {b : Pos} (h : strongPowered w st b = true) :
    blockPowered w st b = true := by simp [blockPowered, h]

end Local

/-! ## The projected network -/

section Build

variable (w : World) (sel : Nat → State) (N : Nat) (cells : List Pos) (kf : Pos → Nat)

/-- The present nodes. -/
def nodesOf : List Node := dedupL (cells.filterMap (nodeOf w sel N))

/-- A least-key cell of node `x` (its representative). -/
noncomputable def repOf (x : Node) : Pos :=
  if h : ∃ c ∈ cells, nodeOf w sel N c = some x ∧
      ∀ c' ∈ cells, nodeOf w sel N c' = some x → kf c ≤ kf c' then Classical.choose h
  else ⟨0, 0, 0⟩

/-- Torch class under a block node's representative. -/
noncomputable def underOf (y : Node) : Option Nat :=
  match y with
  | .S _ _ =>
    if (w ((repOf w sel N cells kf y).step .down)).isTorch = true ∧
        cls w sel N ((repOf w sel N cells kf y).step .down) ≠ 0 then
      some (cls w sel N ((repOf w sel N cells kf y).step .down))
    else none
  | _ => none

/-- Some repeater of class `r` outputs into a cell of node `y`. -/
def Fronted (r : Nat) (y : Node) : Prop :=
  ∃ q, nodeOf w sel N q = some (.R r) ∧ nodeOf w sel N (front w q) = some y

/-- Some torch of class `t` stands under a cell of node `y`. -/
def Belowed (t : Nat) (y : Node) : Prop :=
  ∃ q, nodeOf w sel N q = some (.T t) ∧ nodeOf w sel N (q.step .up) = some y

/-- The projection: every edge that has a physical witness and meets its clause. -/
noncomputable def proj (ls : List Pos) (merged : Bool) : Net where
  nodes := nodesOf w sel N cells
  rank x := kf (repOf w sel N cells kf x)
  under := underOf w sel N cells kf
  below t y := .T t ∈ nodesOf w sel N cells ∧ y ∈ nodesOf w sel N cells ∧
    (∃ s h, y = .S s h ∧ Sub N t h) ∧ Belowed w sel N t y
  attach i y := ∃ l ∈ ls, cls w sel N l = i ∧ nodeOf w sel N (hangOn w l) = some y
  repIn r y := .R r ∈ nodesOf w sel N cells ∧ y ∈ nodesOf w sel N cells ∧
    (∃ s h, y = .S s h ∧ Sub N r h) ∧ Fronted w sel N r y
  repDust r d := .R r ∈ nodesOf w sel N cells ∧ .D d ∈ nodesOf w sel N cells ∧
    (if merged then Sub N r d else r = d) ∧
    kf (repOf w sel N cells kf (.R r)) < kf (repOf w sel N cells kf (.D d)) ∧
    Fronted w sel N r (.D d)

/-- The instance the projection answers: lever classes as inputs. -/
def probOf (ls : List Pos) (outs : List Nat) (merged : Bool) (vocab : Nat → Prop) : Problem where
  N := N
  inputs := ls.map (cls w sel N)
  outputs := outs
  merged := merged
  vocab := vocab

/-- One cell of node `x` per target (or the representative when there is none). -/
noncomputable def pick (x : Node) (g : Pos → Pos) (y : Node) : Pos :=
  if h : ∃ q, nodeOf w sel N q = some x ∧ nodeOf w sel N (g q) = some y then Classical.choose h
  else ⟨0, 0, 0⟩

/-- Witness cells of a node, as many as its cost. -/
noncomputable def wit (net : Net) (x : Node) : List Pos :=
  match x with
  | .T t =>
    if belowTargets net t = [] then [repOf w sel N cells kf x]
    else (belowTargets net t).map (pick w sel N x (fun q => q.step .up))
  | .R r =>
    if repTargets net r = [] then [repOf w sel N cells kf x]
    else (repTargets net r).map (pick w sel N x (front w))
  | _ => [repOf w sel N cells kf x]

end Build

theorem underOf_S (w : World) (sel : Nat → State) (N : Nat) (cells : List Pos) (kf : Pos → Nat)
    (s h : Nat) :
    underOf w sel N cells kf (.S s h) =
      if (w ((repOf w sel N cells kf (.S s h)).step .down)).isTorch = true ∧
          cls w sel N ((repOf w sel N cells kf (.S s h)).step .down) ≠ 0 then
        some (cls w sel N ((repOf w sel N cells kf (.S s h)).step .down))
      else none := rfl

section NodeFacts

variable {w : World} {sel : Nat → State} {N : Nat}

theorem nodeOf_ne_air {c : Pos} {x : Node} (h : nodeOf w sel N c = some x) : w c ≠ .air := by
  intro ha
  simp [nodeOf, ha] at h

theorem nodeOf_solid {c : Pos} (h : w c = .solid) :
    nodeOf w sel N c = some (.S (cls w sel N c) (smask w sel N c)) := by
  simp [nodeOf, h]

theorem nodeOf_dust {c : Pos} (h : w c = .dust) (hc : cls w sel N c ≠ 0) :
    nodeOf w sel N c = some (.D (cls w sel N c)) := by
  simp [nodeOf, h, hc]

theorem nodeOf_torch {c : Pos} {a : Attach} (h : w c = .torch a) (hc : cls w sel N c ≠ 0) :
    nodeOf w sel N c = some (.T (cls w sel N c)) := by
  simp [nodeOf, h, hc]

theorem nodeOf_repeater {c : Pos} {d : Dir4} (h : w c = .repeater d) (hc : cls w sel N c ≠ 0) :
    nodeOf w sel N c = some (.R (cls w sel N c)) := by
  simp [nodeOf, h, hc]

theorem nodeOf_switch {c : Pos} {a : Attach} (h : w c = .switch a) : nodeOf w sel N c = none := by
  simp [nodeOf, h]

theorem nodeOf_eq_S {c : Pos} {s h : Nat} (hn : nodeOf w sel N c = some (.S s h)) :
    w c = .solid ∧ s = cls w sel N c ∧ h = smask w sel N c := by
  unfold nodeOf at hn
  split at hn <;> (try split at hn) <;> simp_all

theorem nodeOf_eq_D {c : Pos} {d : Nat} (hn : nodeOf w sel N c = some (.D d)) :
    w c = .dust ∧ d = cls w sel N c ∧ d ≠ 0 := by
  unfold nodeOf at hn
  split at hn <;> (try split at hn) <;> simp_all

theorem nodeOf_eq_T {c : Pos} {t : Nat} (hn : nodeOf w sel N c = some (.T t)) :
    (∃ a, w c = .torch a) ∧ t = cls w sel N c ∧ t ≠ 0 := by
  unfold nodeOf at hn
  split at hn <;> (try split at hn) <;> simp_all

theorem nodeOf_eq_R {c : Pos} {r : Nat} (hn : nodeOf w sel N c = some (.R r)) :
    (∃ d, w c = .repeater d) ∧ r = cls w sel N c ∧ r ≠ 0 := by
  unfold nodeOf at hn
  split at hn <;> (try split at hn) <;> simp_all

theorem node_cls {c : Pos} {x : Node} (hn : nodeOf w sel N c = some x) :
    x.cls = cls w sel N c := by
  cases x with
  | T t => exact (nodeOf_eq_T hn).2.1
  | S s h => exact (nodeOf_eq_S hn).2.1
  | D d => exact (nodeOf_eq_D hn).2.1
  | R r => exact (nodeOf_eq_R hn).2.1

end NodeFacts

/-! ## Feed inversions -/

section Inv

variable {w : World}

theorem feeds_torch_solid {τ b : Pos} (hτ : (w τ).isTorch = true) (hb : w b = .solid)
    (h : b = τ.step .up) : feeds w τ b .torch .solid = true := by
  subst h
  simp [feeds, hτ, hb, Block.isSolid]

theorem feeds_switch_solid {l : Pos} {a : Attach} (hl : w l = .switch a) :
    feeds w l (l.step a.dir) .switch .solid = true := by
  simp [feeds, hl]

theorem feeds_dust_down {c : Pos} (hc : w c = .dust) :
    feeds w c (c.step .down) .dust .solid = true := by
  simp [feeds, hc, Block.isDust]

theorem feeds_torch_solid_inv {s b : Pos} (h : feeds w s b .torch .solid = true) :
    (w s).isTorch = true ∧ s = b.step .down := by
  simp only [feeds, Bool.and_eq_true, beq_pos] at h
  refine ⟨h.1.1, ?_⟩
  rw [h.1.2, step_up_down]

theorem feeds_rep_solid_inv {s b : Pos} (h : feeds w s b .repeater .solid = true) :
    ∃ d, w s = .repeater d ∧ front w s = b := by
  simp only [feeds] at h
  split at h
  next d hd =>
    simp only [Bool.and_eq_true, beq_pos] at h
    exact ⟨d, hd, by simp [front, hd, h.1]⟩
  next => simp at h

theorem feeds_switch_solid_inv {s b : Pos} (h : feeds w s b .switch .solid = true) :
    ∃ a, w s = .switch a ∧ hangOn w s = b := by
  simp only [feeds] at h
  split at h
  next a ha =>
    simp only [beq_pos] at h
    exact ⟨a, ha, by simp [hangOn, ha, h]⟩
  next => simp at h

theorem feeds_rep_dust_inv {s c : Pos} (h : feeds w s c .repeater .dust = true) :
    ∃ d, w s = .repeater d ∧ front w s = c := by
  simp only [feeds] at h
  split at h
  next d hd =>
    simp only [Bool.and_eq_true, beq_pos] at h
    exact ⟨d, hd, by simp [front, hd, h.1]⟩
  next => simp at h

theorem feeds_torch_dust_inv {s c : Pos} (h : feeds w s c .torch .dust = true) :
    ∃ a, w s = .torch a := by
  simp only [feeds, Bool.and_eq_true] at h
  exact isTorch_iff.1 h.1.1

theorem feeds_solid_dust_inv {s c : Pos} (h : feeds w s c .solid .dust = true) : w s = .solid := by
  simp only [feeds, Bool.and_eq_true, hard] at h
  exact isSolid_iff.1 h.1.1.1

theorem feeds_switch_dust_inv {s c : Pos} (h : feeds w s c .switch .dust = true) :
    ∃ a, w s = .switch a := by
  simp only [feeds] at h
  split at h
  next a ha => exact ⟨a, ha⟩
  next => simp at h

theorem feeds_dust_solid_src {e b : Pos} (h : feeds w e b .dust .solid = true) : w e = .dust := by
  simp only [feeds, Bool.and_eq_true] at h
  exact isDust_iff.1 h.1

/-- The kind of a cell feeding a repeater. -/
theorem feeds_rep_kind {s t : Pos} {f : Source} (h : feeds w s t f .repeater = true) :
    w s = .dust ∨ (∃ a, w s = .torch a) ∨ w s = .solid ∨ (∃ d, w s = .repeater d) ∨
      (∃ a, w s = .switch a) := by
  cases f with
  | dust =>
    simp only [feeds, Bool.and_eq_true] at h
    exact Or.inl (isDust_iff.1 h.1)
  | torch =>
    simp only [feeds, Bool.and_eq_true] at h
    exact Or.inr (Or.inl (isTorch_iff.1 h.1))
  | solid =>
    simp only [feeds, Bool.and_eq_true] at h
    exact Or.inr (Or.inr (Or.inl (isSolid_iff.1 h.1)))
  | repeater =>
    simp only [feeds] at h
    split at h
    next d hd => exact Or.inr (Or.inr (Or.inr (Or.inl ⟨d, hd⟩)))
    next => simp at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a ha => exact Or.inr (Or.inr (Or.inr (Or.inr ⟨a, ha⟩)))
    next => simp at h

end Inv

/-! ## The clauses -/

section Main

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage ρ : Pos → Nat}
  {K : Nat} {enc : Nat → Pos → Bool} {ls : List Pos} {merged : Bool}

theorem mem_cells_of_node (hfin : FiniteWorld w cells) {c : Pos} {x : Node}
    (h : nodeOf w sel N c = some x) : c ∈ cells :=
  Classical.byContradiction fun hc => nodeOf_ne_air h (hfin c hc)

theorem mem_nodesOf (hfin : FiniteWorld w cells) {x : Node} :
    x ∈ nodesOf w sel N cells ↔ ∃ c, nodeOf w sel N c = some x := by
  unfold nodesOf
  rw [mem_dedupL, List.mem_filterMap]
  constructor
  · rintro ⟨c, -, h⟩; exact ⟨c, h⟩
  · rintro ⟨c, h⟩; exact ⟨c, mem_cells_of_node hfin h, h⟩

theorem node_mem (hfin : FiniteWorld w cells) {c : Pos} {x : Node}
    (h : nodeOf w sel N c = some x) : x ∈ nodesOf w sel N cells :=
  (mem_nodesOf hfin).2 ⟨c, h⟩

theorem rep_spec (hfin : FiniteWorld w cells) {kf : Pos → Nat} {x : Node}
    (hx : x ∈ nodesOf w sel N cells) :
    nodeOf w sel N (repOf w sel N cells kf x) = some x ∧
      ∀ c, nodeOf w sel N c = some x → kf (repOf w sel N cells kf x) ≤ kf c := by
  obtain ⟨c0, hc0⟩ := (mem_nodesOf hfin).1 hx
  have hex : ∃ c ∈ cells, nodeOf w sel N c = some x ∧
      ∀ c' ∈ cells, nodeOf w sel N c' = some x → kf c ≤ kf c' :=
    exists_min kf (fun c => nodeOf w sel N c = some x) cells
      ⟨c0, mem_cells_of_node hfin hc0, hc0⟩
  have h := Classical.choose_spec hex
  unfold repOf
  rw [dif_pos hex]
  exact ⟨h.2.1, fun c hc => h.2.2 c (mem_cells_of_node hfin hc) hc⟩

theorem rank_le (hfin : FiniteWorld w cells) {kf : Pos → Nat} {c : Pos} {x : Node}
    (h : nodeOf w sel N c = some x) : kf (repOf w sel N cells kf x) ≤ kf c :=
  (rep_spec hfin (node_mem hfin h)).2 c h

theorem proj_vocab (hfin : FiniteWorld w cells) {vocab : Nat → Prop}
    (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c)) :
    ∀ x ∈ nodesOf w sel N cells, vocab x.cls := by
  intro x hx
  obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hx
  rw [node_cls hc]
  exact hvoc c (nodeOf_ne_air hc)

theorem proj_strong_sub (hfin : FiniteWorld w cells) {s h : Nat}
    (hx : Node.S s h ∈ nodesOf w sel N cells) : Sub N h s := by
  obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hx
  obtain ⟨hw, rfl, rfl⟩ := nodeOf_eq_S hc
  intro k hk hb
  rw [smask_testBit hk] at hb
  rw [cls_testBit hk, onSt_solid hw]
  exact strong_le_block hb

theorem proj_torch (hfin : FiniteWorld w cells) (hS : Support w) (hga : GateAcyclic w stage)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (hρ : ∀ c, ρ c < K) {t : Nat}
    (ht : Node.T t ∈ nodesOf w sel N cells) :
    ∃ c h, Compl N t c ∧ Node.S c h ∈ nodesOf w sel N cells ∧
      key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.S c h)) <
        key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.T t)) := by
  obtain ⟨hτn, -⟩ := rep_spec (kf := key w stage ρ K) hfin ht
  generalize repOf w sel N cells (key w stage ρ K) (.T t) = τ at *
  obtain ⟨⟨a, ha⟩, htc, -⟩ := nodeOf_eq_T hτn
  have hb : w (τ.step a.dir) = .solid := isSolid_iff.1 (hS.torch τ a ha)
  have hbn := nodeOf_solid (sel := sel) (N := N) hb
  refine ⟨cls w sel N (τ.step a.dir), smask w sel N (τ.step a.dir), ?_, node_mem hfin hbn, ?_⟩
  · intro k hk
    rw [cls_testBit hk, htc, cls_testBit hk, torch_on (hsel k hk) ha hb, Bool.not_not]
  · exact Nat.lt_of_le_of_lt (rank_le hfin hbn) (key_lt_of_stage hρ (hga.2 τ a ha))

theorem proj_attach_wf (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (hll : LeverList w ls) {x : Nat} {y : Node}
    (h : ∃ l ∈ ls, cls w sel N l = x ∧ nodeOf w sel N (hangOn w l) = some y) :
    x ∈ ls.map (cls w sel N) ∧ y ∈ nodesOf w sel N cells ∧ ∃ s h, y = .S s h ∧ Sub N x h := by
  obtain ⟨l, hl, rfl, hy⟩ := h
  obtain ⟨a, ha⟩ := hll.switch l hl
  have hhang : hangOn w l = l.step a.dir := by simp [hangOn, ha]
  rw [hhang] at hy
  have hb : w (l.step a.dir) = .solid := isSolid_iff.1 (hS.switch l a ha)
  rw [nodeOf_solid hb] at hy
  injection hy with hy
  subst hy
  refine ⟨List.mem_map.2 ⟨l, hl, rfl⟩, node_mem hfin (nodeOf_solid hb), _, _, rfl, ?_⟩
  intro k hk hx
  rw [cls_testBit hk, onSt_switch ha] at hx
  rw [smask_testBit hk]
  exact strong_of_gate hb (Or.inr (Or.inr rfl)) (feeds_switch_solid ha) hx

theorem lever_cls_testBit (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) {l : Pos} {a : Attach}
    (hl : w l = .switch a) {k : Nat} (hk : k < N) : (cls w sel N l).testBit k = enc k l := by
  rw [cls_testBit hk, switch_on (hsel k hk) hl]

theorem proj_attach_one (hfin : FiniteWorld w cells) (hS : Support w)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (hll : LeverList w ls)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q) :
    ∀ i ∈ ls.map (cls w sel N),
      (∃ y, ∃ l ∈ ls, cls w sel N l = i ∧ nodeOf w sel N (hangOn w l) = some y) ∧
      ∀ y y', (∃ l ∈ ls, cls w sel N l = i ∧ nodeOf w sel N (hangOn w l) = some y) →
        (∃ l ∈ ls, cls w sel N l = i ∧ nodeOf w sel N (hangOn w l) = some y') → y = y' := by
  intro i hi
  obtain ⟨l, hl, rfl⟩ := List.mem_map.1 hi
  obtain ⟨a, ha⟩ := hll.switch l hl
  have hb : w (hangOn w l) = .solid := by
    simp only [hangOn, ha]
    exact isSolid_iff.1 (hS.switch l a ha)
  refine ⟨⟨_, l, hl, rfl, nodeOf_solid hb⟩, ?_⟩
  rintro y y' ⟨l1, hl1, h1, hy1⟩ ⟨l2, hl2, h2, hy2⟩
  have heq : l1 = l2 := by
    apply hlin l1 hl1 l2 hl2
    intro k hk
    obtain ⟨a1, ha1⟩ := hll.switch l1 hl1
    obtain ⟨a2, ha2⟩ := hll.switch l2 hl2
    rw [← lever_cls_testBit hsel ha1 hk, ← lever_cls_testBit hsel ha2 hk, h1, h2]
  subst heq
  rw [hy1] at hy2
  exact Option.some.inj hy2

theorem proj_under_wf (hfin : FiniteWorld w cells) (hga : GateAcyclic w stage)
    {y : Node} {x : Nat} (hy : y ∈ nodesOf w sel N cells)
    (hu : underOf w sel N cells (key w stage ρ K) y = some x) :
    (Node.T x ∈ nodesOf w sel N cells ∧ y ∈ nodesOf w sel N cells ∧
      (∃ s h, y = .S s h ∧ Sub N x h) ∧ Belowed w sel N x y) ∧
      key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.T x)) <
        key w stage ρ K (repOf w sel N cells (key w stage ρ K) y) := by
  cases y with
  | T _ | D _ | R _ => simp [underOf] at hu
  | S s h =>
    obtain ⟨hbn, -⟩ := rep_spec (kf := key w stage ρ K) hfin hy
    rw [underOf_S] at hu
    generalize repOf w sel N cells (key w stage ρ K) (.S s h) = b at *
    split at hu
    · next hc =>
      injection hu with hu
      subst hu
      obtain ⟨a, ha⟩ := isTorch_iff.1 hc.1
      have hτn := nodeOf_torch (sel := sel) (N := N) ha hc.2
      obtain ⟨hb, rfl, rfl⟩ := nodeOf_eq_S hbn
      have hfeed : feeds w (b.step .down) b .torch .solid = true :=
        feeds_torch_solid hc.1 hb (step_down_up b).symm
      refine ⟨⟨node_mem hfin hτn, hy, ⟨_, _, rfl, ?_⟩, b.step .down, hτn, ?_⟩, ?_⟩
      · intro k hk hx
        rw [cls_testBit hk, onSt_torch ha] at hx
        rw [smask_testBit hk]
        exact strong_of_gate hb (Or.inl rfl) hfeed hx
      · rw [step_down_up]; exact hbn
      · refine Nat.lt_of_le_of_lt (rank_le hfin hτn) ?_
        apply key_lt_gate_wire (hga.1 _ _ _ _ hfeed).1
        · simp [ha, isWire]
        · simp [hb, isWire]
    · simp at hu

theorem proj_strong (hfin : FiniteWorld w cells) (hga : GateAcyclic w stage)
    (hll : LeverList w ls) {s h : Nat} (hy : Node.S s h ∈ nodesOf w sel N cells) {k : Nat}
    (hk : k < N) (hh : h.testBit k = true) :
    ∃ x, x.testBit k = true ∧
      (underOf w sel N cells (key w stage ρ K) (.S s h) = some x ∨
        (∃ l ∈ ls, cls w sel N l = x ∧ nodeOf w sel N (hangOn w l) = some (.S s h)) ∨
        ((Node.R x ∈ nodesOf w sel N cells ∧ Node.S s h ∈ nodesOf w sel N cells ∧
          (∃ s' h', Node.S s h = .S s' h' ∧ Sub N x h') ∧ Fronted w sel N x (.S s h)) ∧
          key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.R x)) <
            key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.S s h)))) := by
  obtain ⟨hbn, -⟩ := rep_spec (kf := key w stage ρ K) hfin hy
  rw [underOf_S]
  generalize repOf w sel N cells (key w stage ρ K) (.S s h) = b at *
  obtain ⟨hb, hs, hhb⟩ := nodeOf_eq_S hbn
  rw [hhb, smask_testBit hk] at hh
  obtain ⟨s', f, hf, hfeed, hl⟩ := (strongPowered_iff hb).1 hh
  rcases hf with rfl | rfl | rfl
  · obtain ⟨ht, rfl⟩ := feeds_torch_solid_inv hfeed
    obtain ⟨a, ha⟩ := isTorch_iff.1 ht
    have hbit : (cls w sel N (b.step .down)).testBit k = true := by
      rw [cls_testBit hk, onSt_torch ha]; exact hl
    have hne : cls w sel N (b.step .down) ≠ 0 := fun h0 => by rw [h0] at hbit; simp at hbit
    refine ⟨_, hbit, Or.inl ?_⟩
    rw [if_pos ⟨ht, hne⟩]
  · obtain ⟨d, hd, hfr⟩ := feeds_rep_solid_inv hfeed
    have hbit : (cls w sel N s').testBit k = true := by
      rw [cls_testBit hk, onSt_repeater hd]; exact hl
    have hne : cls w sel N s' ≠ 0 := fun h0 => by rw [h0] at hbit; simp at hbit
    have hrn := nodeOf_repeater (sel := sel) (N := N) hd hne
    refine ⟨_, hbit, Or.inr (Or.inr ⟨⟨node_mem hfin hrn, hy, ⟨_, _, rfl, ?_⟩, s', hrn, ?_⟩, ?_⟩)⟩
    · intro j hj hx
      rw [cls_testBit hj, onSt_repeater hd] at hx
      rw [hhb, smask_testBit hj]
      exact strong_of_gate hb (Or.inr (Or.inl rfl)) hfeed hx
    · rw [hfr]; exact hbn
    · refine Nat.lt_of_le_of_lt (rank_le hfin hrn) ?_
      apply key_lt_gate_wire (hga.1 _ _ _ _ hfeed).1
      · simp [hd, isWire]
      · simp [hb, isWire]
  · obtain ⟨a, ha, hhang⟩ := feeds_switch_solid_inv hfeed
    have hbit : (cls w sel N s').testBit k = true := by
      rw [cls_testBit hk, onSt_switch ha]; exact hl
    exact ⟨_, hbit, Or.inr (Or.inl ⟨s', hll.all s' a ha, rfl, by rw [hhang]; exact hbn⟩)⟩

theorem proj_contrib (hfin : FiniteWorld w cells) (hga : GateAcyclic w stage)
    (hll : LeverList w ls) (hW : WireRanked w sel N ρ K merged) {s h : Nat}
    (hy : Node.S s h ∈ nodesOf w sel N cells) {k : Nat} (hk : k < N) (hs : s.testBit k = true) :
    (∃ x, x.testBit k = true ∧
      (underOf w sel N cells (key w stage ρ K) (.S s h) = some x ∨
        (∃ l ∈ ls, cls w sel N l = x ∧ nodeOf w sel N (hangOn w l) = some (.S s h)) ∨
        ((Node.R x ∈ nodesOf w sel N cells ∧ Node.S s h ∈ nodesOf w sel N cells ∧
          (∃ s' h', Node.S s h = .S s' h' ∧ Sub N x h') ∧ Fronted w sel N x (.S s h)) ∧
          key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.R x)) <
            key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.S s h))))) ∨
      ∃ x, x.testBit k = true ∧ Node.D x ∈ nodesOf w sel N cells ∧ Sub N x s ∧
        key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.D x)) <
          key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.S s h)) := by
  obtain ⟨hbn, -⟩ := rep_spec (kf := key w stage ρ K) hfin hy
  obtain ⟨hb, hsb, hhb⟩ := nodeOf_eq_S hbn
  by_cases hst : strongPowered w (sel k) (repOf w sel N cells (key w stage ρ K) (.S s h)) = true
  · left
    apply proj_strong hfin hga hll hy hk
    rw [hhb, smask_testBit hk]; exact hst
  · right
    have hbp : blockPowered w (sel k) (repOf w sel N cells (key w stage ρ K) (.S s h)) = true := by
      rw [hsb, cls_testBit hk, onSt_solid hb] at hs; exact hs
    obtain ⟨e, hfeed, hlev, hρe⟩ := hW.weak _ k hb hk hbp (Bool.eq_false_iff.2 hst)
    have he := feeds_dust_solid_src hfeed
    have hbit : (cls w sel N e).testBit k = true := by
      rw [cls_testBit hk, onSt_dust he]; simpa using hlev
    have hne : cls w sel N e ≠ 0 := fun h0 => by rw [h0] at hbit; simp at hbit
    have hen := nodeOf_dust (sel := sel) (N := N) he hne
    refine ⟨_, hbit, node_mem hfin hen, ?_, ?_⟩
    · intro j hj hx
      rw [cls_testBit hj, onSt_dust he] at hx
      rw [hsb, cls_testBit hj, onSt_solid hb]
      exact block_of_dust hb hfeed (by simpa using hx)
    · refine Nat.lt_of_le_of_lt (rank_le hfin hen) ?_
      exact key_lt_wire hW.bound (hga.1 _ _ _ _ hfeed).1 (by simp [he, isWire])
        (by simp [hb, isWire]) hρe

theorem proj_dust_support (hfin : FiniteWorld w cells) (hS : Support w) {d : Nat}
    (hd : Node.D d ∈ nodesOf w sel N cells) :
    ∃ s h, Node.S s h ∈ nodesOf w sel N cells ∧ Sub N d s := by
  obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hd
  obtain ⟨hcw, rfl, -⟩ := nodeOf_eq_D hc
  have hb : w (c.step .down) = .solid := isSolid_iff.1 (hS.dust c hcw)
  refine ⟨_, _, node_mem hfin (nodeOf_solid hb), ?_⟩
  intro j hj hx
  rw [cls_testBit hj, onSt_dust hcw] at hx
  rw [cls_testBit hj, onSt_solid hb]
  exact block_of_dust hb (feeds_dust_down hcw) (by simpa using hx)

theorem proj_dust (hfin : FiniteWorld w cells) (hS : Support w) (hga : GateAcyclic w stage)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (hll : LeverList w ls)
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) {outs : List Nat}
    {vocab : Nat → Prop} {d : Nat} (hd : Node.D d ∈ nodesOf w sel N cells) {k : Nat}
    (hk : k < N) (hbk : d.testBit k = true) :
    DustSrc (probOf w sel N ls outs merged vocab)
      (proj w sel N cells (key w stage ρ K) ls merged) d k := by
  unfold DustSrc
  simp only [proj, probOf]
  obtain ⟨hcn, -⟩ := rep_spec (kf := key w stage ρ K) hfin hd
  generalize repOf w sel N cells (key w stage ρ K) (.D d) = c at *
  obtain ⟨hcw, hdc, hd0⟩ := nodeOf_eq_D hcn
  have hlev : 0 < (sel k).level c := by
    rw [hdc, cls_testBit hk, onSt_dust hcw] at hbk; simpa using hbk
  obtain ⟨σ, c', f, hconn, hfd, hfeed, hdel, hρσ, hexact⟩ := hW.dust c k hcw hk hlev
  have hc'w := dustConn_isDust hcw hconn
  have hstage := dustConn_stage hga.1 hconn
  have hon := dustConn_on hU hconn
  have hσle : stage σ ≤ stage c := hstage ▸ (hga.1 _ _ _ _ hfeed).1
  have hcwire : isWire (w c) = true := by simp [hcw, isWire]
  have hxk : (toMask (fun j => physDelivers w (sel j) σ f .dust) N).testBit k = true := by
    simp [testBit_toMask, hk, hdel]
  have hsub : Sub N (toMask (fun j => physDelivers w (sel j) σ f .dust) N) d := by
    intro j hj hxj
    have hdj := (testBit_lt_of_toMask hxj).2
    rw [hdc, cls_testBit hj, hon j hj]
    exact dust_driven hS (hsel j hj) hc'w hfd hfeed hdj
  have hmode : (if merged then Sub N (toMask (fun j => physDelivers w (sel j) σ f .dust) N) d
      else toMask (fun j => physDelivers w (sel j) σ f .dust) N = d) := by
    cases merged
    · simp only [Bool.false_eq_true, ite_false]
      rw [hdc]
      exact toMask_congr (fun j hj => hexact rfl j hj)
    · simpa using hsub
  have hc'n : nodeOf w sel N c' = some (.D d) := by
    have hcc : cls w sel N c' = d := by rw [hdc]; exact (cls_eq_of hon).symm
    rw [← hcc]
    exact nodeOf_dust hc'w (by rw [hcc]; exact hd0)
  cases f with
  | dust => exact absurd rfl hfd
  | torch =>
    obtain ⟨a, ha⟩ := feeds_torch_dust_inv hfeed
    have hx : toMask (fun j => physDelivers w (sel j) σ .torch .dust) N = cls w sel N σ :=
      toMask_congr (fun j _ => by simp [physDelivers, onSt_torch ha])
    rw [hx] at hxk hmode
    have hne : cls w sel N σ ≠ 0 := fun h0 => by rw [h0] at hxk; simp at hxk
    have hσn := nodeOf_torch (sel := sel) (N := N) ha hne
    refine ⟨_, hxk, hmode, Or.inr (Or.inl ⟨node_mem hfin hσn, ?_⟩)⟩
    exact Nat.lt_of_le_of_lt (rank_le hfin hσn)
      (key_lt_gate_wire hσle (by simp [ha, isWire]) hcwire)
  | repeater =>
    obtain ⟨d0, hd0w, hfr⟩ := feeds_rep_dust_inv hfeed
    have hx : toMask (fun j => physDelivers w (sel j) σ .repeater .dust) N = cls w sel N σ :=
      toMask_congr (fun j _ => by simp [physDelivers, onSt_repeater hd0w])
    rw [hx] at hxk hmode
    have hne : cls w sel N σ ≠ 0 := fun h0 => by rw [h0] at hxk; simp at hxk
    have hσn := nodeOf_repeater (sel := sel) (N := N) hd0w hne
    refine ⟨_, hxk, hmode, Or.inr (Or.inr (Or.inl ⟨node_mem hfin hσn, hd, hmode, ?_,
      σ, hσn, by rw [hfr]; exact hc'n⟩))⟩
    exact Nat.lt_of_le_of_lt (rank_le hfin hσn)
      (key_lt_gate_wire hσle (by simp [hd0w, isWire]) hcwire)
  | solid =>
    have hsw := feeds_solid_dust_inv hfeed
    have hx : toMask (fun j => physDelivers w (sel j) σ .solid .dust) N = smask w sel N σ :=
      toMask_congr (fun j _ => by simp [physDelivers])
    rw [hx] at hxk hmode
    have hne : smask w sel N σ ≠ 0 := fun h0 => by rw [h0] at hxk; simp at hxk
    have hσn := nodeOf_solid (sel := sel) (N := N) hsw
    refine ⟨_, hxk, hmode, Or.inr (Or.inr (Or.inr (Or.inr ⟨hne, _, node_mem hfin hσn, ?_⟩)))⟩
    exact Nat.lt_of_le_of_lt (rank_le hfin hσn)
      (key_lt_wire hW.bound hσle (by simp [hsw, isWire]) hcwire (hρσ rfl))
  | switch =>
    obtain ⟨a, ha⟩ := feeds_switch_dust_inv hfeed
    have hx : toMask (fun j => physDelivers w (sel j) σ .switch .dust) N = cls w sel N σ :=
      toMask_congr (fun j _ => by simp [physDelivers, onSt_switch ha])
    rw [hx] at hxk hmode
    exact ⟨_, hxk, hmode, Or.inl ⟨List.mem_map.2 ⟨σ, hll.all σ a ha, rfl⟩, key_pos_wire hcwire⟩⟩

theorem proj_rep (hfin : FiniteWorld w cells) (hS : Support w) (hga : GateAcyclic w stage)
    (hsel : ∀ k, k < N → Settled w (sel k) (enc k)) (hll : LeverList w ls)
    (hρ : ∀ c, ρ c < K) {r : Nat} (hr : Node.R r ∈ nodesOf w sel N cells) :
    (r ∈ ls.map (cls w sel N) ∧ 0 < key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.R r))) ∨
    (∃ h, Node.S r h ∈ nodesOf w sel N cells ∧
      key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.S r h)) <
        key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.R r))) ∨
    (Node.D r ∈ nodesOf w sel N cells ∧
      key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.D r)) <
        key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.R r))) ∨
    (Node.T r ∈ nodesOf w sel N cells ∧
      key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.T r)) <
        key w stage ρ K (repOf w sel N cells (key w stage ρ K) (.R r))) := by
  obtain ⟨hqn, hmin⟩ := rep_spec (kf := key w stage ρ K) hfin hr
  generalize repOf w sel N cells (key w stage ρ K) (.R r) = q at *
  obtain ⟨⟨d, hd⟩, hrc, hr0⟩ := nodeOf_eq_R hqn
  obtain ⟨k, hk, hon⟩ := exists_on_of_cls_ne (hrc ▸ hr0)
  rw [onSt_repeater hd] at hon
  have hin : repeaterInput w (sel k) q d = true := by
    have hset := hsel k hk q
    simp only [cellSettled, hd, beq_iff_eq] at hset
    rw [← hset]; exact hon
  obtain ⟨s, f, hfeed, -⟩ := (repeaterInput_iff hS hd).1 hin
  have hcls : r = cls w sel N s :=
    hrc.trans (cls_eq_of (fun j hj => rep_on hS (hsel j hj) hd hfeed))
  have hlt : key w stage ρ K s < key w stage ρ K q :=
    key_lt_of_stage hρ ((hga.1 _ _ _ _ hfeed).2 rfl)
  have hs0 : cls w sel N s ≠ 0 := hcls ▸ hr0
  rcases feeds_rep_kind hfeed with hs | ⟨a, hs⟩ | hs | ⟨d', hs⟩ | ⟨a, hs⟩
  · have hn := nodeOf_dust (sel := sel) (N := N) hs hs0
    rw [← hcls] at hn
    exact Or.inr (Or.inr (Or.inl ⟨node_mem hfin hn, Nat.lt_of_le_of_lt (rank_le hfin hn) hlt⟩))
  · have hn := nodeOf_torch (sel := sel) (N := N) hs hs0
    rw [← hcls] at hn
    exact Or.inr (Or.inr (Or.inr ⟨node_mem hfin hn, Nat.lt_of_le_of_lt (rank_le hfin hn) hlt⟩))
  · have hn := nodeOf_solid (sel := sel) (N := N) hs
    rw [← hcls] at hn
    exact Or.inr (Or.inl ⟨_, node_mem hfin hn, Nat.lt_of_le_of_lt (rank_le hfin hn) hlt⟩)
  · exfalso
    have hn := nodeOf_repeater (sel := sel) (N := N) hs hs0
    rw [← hcls] at hn
    have := hmin s hn
    omega
  · exact Or.inl ⟨List.mem_map.2 ⟨s, hll.all s a hs, hcls.symm⟩,
      Nat.lt_of_le_of_lt (Nat.zero_le _) hlt⟩

theorem proj_rep_support (hfin : FiniteWorld w cells) (hS : Support w) {r : Nat}
    (hr : Node.R r ∈ nodesOf w sel N cells) : ∃ s h, Node.S s h ∈ nodesOf w sel N cells := by
  obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hr
  obtain ⟨⟨d, hd⟩, -, -⟩ := nodeOf_eq_R hc
  have hb : w (c.step .down) = .solid := isSolid_iff.1 (hS.repeater c d hd)
  exact ⟨_, _, node_mem hfin (nodeOf_solid hb)⟩

theorem proj_outputs (hfin : FiniteWorld w cells) {outs : List (Pos × Nat)}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2) :
    ∀ o ∈ outs.map (·.2), Node.T o ∈ nodesOf w sel N cells ∨ Node.D o ∈ nodesOf w sel N cells ∨
      Node.R o ∈ nodesOf w sel N cells := by
  intro o ho
  obtain ⟨⟨p, o⟩, hpo, rfl⟩ := List.mem_map.1 ho
  obtain ⟨hcell, h0, hc⟩ := hout _ hpo
  simp only at hcell h0 hc ⊢
  rw [← hc] at h0 ⊢
  rcases hcell with hp | ⟨d, hp⟩ | ⟨a, hp⟩
  · exact Or.inr (Or.inl (node_mem hfin (nodeOf_dust hp h0)))
  · exact Or.inr (Or.inr (node_mem hfin (nodeOf_repeater hp h0)))
  · exact Or.inl (node_mem hfin (nodeOf_torch hp h0))

end Main

/-! ## Cost -/

section Count

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {ls : List Pos}
  {merged : Bool}

theorem pick_spec {x y : Node} {g : Pos → Pos}
    (h : ∃ q, nodeOf w sel N q = some x ∧ nodeOf w sel N (g q) = some y) :
    nodeOf w sel N (pick w sel N x g y) = some x ∧ nodeOf w sel N (g (pick w sel N x g y)) = some y := by
  unfold pick
  rw [dif_pos h]
  exact Classical.choose_spec h

/-- Picked cells of distinct targets are distinct, and the list has the target count. -/
theorem picks_ok {x : Node} {g : Pos → Pos} {ys : List Node} (hys : ys.Nodup)
    (h : ∀ y ∈ ys, ∃ q, nodeOf w sel N q = some x ∧ nodeOf w sel N (g q) = some y) :
    (ys.map (pick w sel N x g)).Nodup ∧ ∀ c ∈ ys.map (pick w sel N x g), nodeOf w sel N c = some x := by
  refine ⟨nodup_map_on _ ?_ hys, ?_⟩
  · intro a ha b hb hab
    have h1 := (pick_spec (h a ha)).2
    have h2 := (pick_spec (h b hb)).2
    rw [hab, h2] at h1
    exact (Option.some.inj h1).symm
  · intro c hc
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hc
    exact (pick_spec (h y hy)).1

theorem wit_ok (hfin : FiniteWorld w cells) (kf : Pos → Nat) {x : Node}
    (hx : x ∈ nodesOf w sel N cells) :
    (wit w sel N cells kf (proj w sel N cells kf ls merged) x).Nodup ∧
      (∀ c ∈ wit w sel N cells kf (proj w sel N cells kf ls merged) x, nodeOf w sel N c = some x) ∧
      (wit w sel N cells kf (proj w sel N cells kf ls merged) x).length =
        nodeCost (proj w sel N cells kf ls merged) x := by
  have hrep := (rep_spec (kf := kf) hfin hx).1
  have hsingle : ([repOf w sel N cells kf x] : List Pos).Nodup := List.nodup_cons.2 ⟨by simp, List.nodup_nil⟩
  have hnd : (nodesOf w sel N cells).Nodup := nodup_dedupL _
  cases x with
  | T t =>
    unfold wit
    simp only [nodeCost, belowCnt]
    split
    · next he => exact ⟨hsingle, by simpa using hrep, by simp [he]⟩
    · next he =>
      have hys : (belowTargets (proj w sel N cells kf ls merged) t).Nodup := nodup_filter _ hnd
      have hb : ∀ y ∈ belowTargets (proj w sel N cells kf ls merged) t,
          ∃ q, nodeOf w sel N q = some (.T t) ∧ nodeOf w sel N (q.step .up) = some y := by
        intro y hy
        simp only [belowTargets, List.mem_filter, decide_eq_true_eq] at hy
        exact hy.2.2.2.2
      obtain ⟨h1, h2⟩ := picks_ok hys hb
      have hpos : 0 < (belowTargets (proj w sel N cells kf ls merged) t).length :=
        List.length_pos_iff.2 he
      refine ⟨h1, h2, ?_⟩
      rw [List.length_map]
      omega
  | R r =>
    unfold wit
    simp only [nodeCost, repCnt]
    split
    · next he => exact ⟨hsingle, by simpa using hrep, by simp [he]⟩
    · next he =>
      have hys : (repTargets (proj w sel N cells kf ls merged) r).Nodup := by
        unfold repTargets
        rw [List.nodup_append]
        refine ⟨nodup_filter _ hnd, nodup_filter _ hnd, ?_⟩
        intro a ha b hb hab
        subst hab
        simp only [List.mem_filter, decide_eq_true_eq] at ha hb
        obtain ⟨-, -, -, ⟨s, h, rfl, -⟩, -⟩ := ha
        obtain ⟨-, d, hd, -⟩ := hb
        cases hd
      have hb : ∀ y ∈ repTargets (proj w sel N cells kf ls merged) r,
          ∃ q, nodeOf w sel N q = some (.R r) ∧ nodeOf w sel N (front w q) = some y := by
        intro y hy
        simp only [repTargets, List.mem_append, List.mem_filter, decide_eq_true_eq] at hy
        rcases hy with ⟨-, hy⟩ | ⟨-, d, rfl, hy⟩
        · exact hy.2.2.2
        · exact hy.2.2.2.2
      obtain ⟨h1, h2⟩ := picks_ok hys hb
      have hpos : 0 < (repTargets (proj w sel N cells kf ls merged) r).length :=
        List.length_pos_iff.2 he
      refine ⟨h1, h2, ?_⟩
      rw [List.length_map]
      omega
  | S s h =>
    unfold wit
    exact ⟨hsingle, by simpa using hrep, by simp [nodeCost]⟩
  | D d =>
    unfold wit
    exact ⟨hsingle, by simpa using hrep, by simp [nodeCost]⟩

/-- **Counting.** Levers and the witness cells of the nodes are distinct non-air cells. -/
theorem proj_count (hfin : FiniteWorld w cells) (hll : LeverList w ls) (hln : ls.Nodup)
    (kf : Pos → Nat) :
    ls.length + cost (proj w sel N cells kf ls merged) ≤ blocks w cells := by
  have hnd : (nodesOf w sel N cells).Nodup := nodup_dedupL _
  let W := wit w sel N cells kf (proj w sel N cells kf ls merged)
  have hok : ∀ x ∈ nodesOf w sel N cells, (W x).Nodup ∧ (∀ c ∈ W x, nodeOf w sel N c = some x) ∧
      (W x).length = nodeCost (proj w sel N cells kf ls merged) x := fun x hx => wit_ok hfin kf hx
  have hflat : ((nodesOf w sel N cells).flatMap W).Nodup :=
    nodup_flatMap_fiber (nodeOf w sel N) W _ hnd (fun x hx => ⟨(hok x hx).1, (hok x hx).2.1⟩)
  have hL : (ls ++ (nodesOf w sel N cells).flatMap W).Nodup := by
    rw [List.nodup_append]
    refine ⟨hln, hflat, ?_⟩
    intro a ha b hb hab
    subst hab
    obtain ⟨x, -, hax⟩ := List.mem_flatMap.1 hb
    obtain ⟨x', hx', hax'⟩ := List.mem_flatMap.1 hb
    obtain ⟨sa, hsa⟩ := hll.switch a ha
    have := (hok x' hx').2.1 a hax'
    rw [nodeOf_switch hsa] at this
    cases this
  have hsub : ls ++ (nodesOf w sel N cells).flatMap W ⊆ cells.filter fun p => w p != .air := by
    intro c hc
    rw [List.mem_filter]
    have hna : w c ≠ .air := by
      rcases List.mem_append.1 hc with hc | hc
      · obtain ⟨a, ha⟩ := hll.switch c hc
        rw [ha]; simp
      · obtain ⟨x, hx, hcx⟩ := List.mem_flatMap.1 hc
        exact nodeOf_ne_air ((hok x hx).2.1 c hcx)
    exact ⟨Classical.byContradiction fun h => hna (hfin c h), by simpa using hna⟩
  have hlen := ClassNetwork.length_le_of_nodup_subset _ _ hL hsub
  rw [List.length_append, List.length_flatMap] at hlen
  have hmap : (nodesOf w sel N cells).map (fun x => (W x).length) =
      (nodesOf w sel N cells).map (nodeCost (proj w sel N cells kf ls merged)) :=
    List.map_congr_left (fun x hx => (hok x hx).2.2)
  rw [hmap] at hlen
  exact hlen

end Count

/-! ## The theorem -/

section Theorem

variable {w : World} {sel : Nat → State} {N : Nat} {cells : List Pos} {stage ρ : Pos → Nat}
  {K : Nat} {enc : Nat → Pos → Bool} {ls : List Pos} {merged : Bool}

/--
**Every layout projects to a class network.** Under the hypotheses of the module
docstring, the projection `proj` is a `ClassNet` of the instance whose inputs are the
lever classes and whose outputs are the observed masks, in the mode `merged`, and the
levers plus the network cost are at most the non-air blocks.
-/
theorem phys_projects_to_network (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) :
    ClassNet (probOf w sel N ls (outs.map (·.2)) merged vocab)
        (proj w sel N cells (key w stage ρ K) ls merged) ∧
      ls.length + cost (proj w sel N cells (key w stage ρ K) ls merged) ≤ blocks w cells := by
  refine ⟨{
    nodup := nodup_dedupL _
    vocab := proj_vocab hfin hvoc
    torch_ne := fun t ht => by
      obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 ht
      exact (nodeOf_eq_T hc).2.2
    dust_ne := fun d hd => by
      obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hd
      exact (nodeOf_eq_D hc).2.2
    rep_ne := fun r hr => by
      obtain ⟨c, hc⟩ := (mem_nodesOf hfin).1 hr
      exact (nodeOf_eq_R hc).2.2
    strong_sub := fun s h hx => proj_strong_sub hfin hx
    torch := fun t ht => proj_torch hfin hS hga hsel hW.bound ht
    below_wf := fun x y h => ⟨h.1, h.2.1, h.2.2.1⟩
    attach_wf := fun x y h => proj_attach_wf hfin hS hsel hll h
    repIn_wf := fun x y h => ⟨h.1, h.2.1, h.2.2.1⟩
    attach_one := proj_attach_one hfin hS hsel hll hlin
    under_wf := fun y x hy hu => proj_under_wf hfin hga hy hu
    strong := fun s h hy k hk hh => proj_strong hfin hga hll hy hk hh
    contrib := fun s h hy k hk hs => proj_contrib hfin hga hll hW hy hk hs
    dust_support := fun d hd => proj_dust_support hfin hS hd
    repDust_wf := fun r d h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩
    dust := fun d hd k hk hb _ => proj_dust hfin hS hga hsel hll hU hW hd hk hb
    rep := fun r hr => proj_rep hfin hS hga hsel hll hW.bound hr
    rep_support := fun r hr => proj_rep_support hfin hS hr
    outputs := proj_outputs hfin hout }, proj_count hfin hll hln _⟩

/-- What an output cell shows (`obsAt`) is its `onSt`. -/
theorem obsAt_eq_onSt {o : Pos} (ho : OutCell w o) (st : State) : obsAt w o st = onSt w st o := by
  rcases ho with ho | ⟨d, ho⟩ | ⟨a, ho⟩
  · simp [obsAt, onSt, ho, Block.isDust]
  · simp [obsAt, onSt, ho, Block.isDust]
  · simp [obsAt, onSt, ho, Block.isDust]

/-- **The same, with outputs given by `ImplementsAll`** (as in `block_bound_sound`): output
`o` shows the truth table `φ` (non-zero on the `N` cases) in every settled state. -/
theorem phys_projects_to_network_impl (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × (Nat → Bool))}
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ ImplementsAll w enc (obsAt w o.1) o.2 ∧
      toMask o.2 N ≠ 0)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) :
    ClassNet (probOf w sel N ls (outs.map fun o => toMask o.2 N) merged vocab)
        (proj w sel N cells (key w stage ρ K) ls merged) ∧
      ls.length + cost (proj w sel N cells (key w stage ρ K) ls merged) ≤ blocks w cells := by
  have h := phys_projects_to_network (outs := outs.map fun o => (o.1, toMask o.2 N)) hfin hS hga
    hsel hll hln hlin ?_ hvoc hU hW
  · rw [List.map_map] at h
    exact h
  · intro o ho
    obtain ⟨⟨p, φ⟩, hpo, rfl⟩ := List.mem_map.1 ho
    obtain ⟨hcell, himp, h0⟩ := hout _ hpo
    refine ⟨hcell, h0, ?_⟩
    apply toMask_congr
    intro k hk
    rw [← obsAt_eq_onSt hcell]
    exact (himp k).2 _ (hsel k hk)

/--
**The class-network bound is a block lower bound.** If every `ClassNet` of the
projected instance whose ranks lie in `1..cost` (the Rust order-encoding range, see
`compress_classNet`) has `levers + cost ≥ L`, then the layout has at least `L` blocks.
This is the lower-bound use of `class_floor` and of the N3/N4 cube covers.
-/
theorem class_network_bound_sound (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) {L : Nat}
    (hL : ∀ net, ClassNet (probOf w sel N ls (outs.map (·.2)) merged vocab) net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) →
      L ≤ (probOf w sel N ls (outs.map (·.2)) merged vocab).inputs.length + cost net) :
    L ≤ blocks w cells := by
  obtain ⟨hnet, hcount⟩ :=
    phys_projects_to_network hfin hS hga hsel hll hln hlin hout hvoc hU hW
  obtain ⟨hc, hcost, hrange⟩ := compress_classNet hnet
  have := hL _ hc (fun x hx => by rw [hcost]; exact hrange x hx)
  simp only [probOf, List.length_map] at this
  rw [hcost] at this
  omega

end Theorem

end RedstoneFormal.Domain.Proj
