import RedstoneFormal.Domain.OrClosure
import RedstoneFormal.Domain.BlockSearch

/-!
# Domain theory: a lower bound on the number of blocks

Layer (B) of `docs/formal_layers_plan.md`, on the physical semantics S0 only; no
Φ, no box, no encoding. The account, the measured gaps against the Exact placer
and the failures are in `docs/block_lower_bound.md`.

**Theorem (`block_bound_sound`).** Let `w` be a finite world whose torches `ts`
are ordered (`TorchOrdered`, which follows from `Staged`), whose levers `ls` are
exactly its switches, one per input bit, and whose torches and levers hang on
solid blocks (`Attached`). If every output cell (dust, a repeater or a torch)
shows its function in every settled state (`ImplementsAll`), then

  `blockBound n fs fuel ≤ blocks w cells`

where `blockBound` (`BlockSearch.lean`) is `n + N + max 1 N + w*`: `N` torch
functions are needed to make every output an OR of levers and torches, and
`w* = 1` when no set of `N` functions builds every output as a torch with each
torch reading at most one other torch.

**Proof.**
1. *Every torch is a NOR, every output an OR* (`torch_nor`, `output_or`). Pin the
   torches to the values of a settled state. The least cut state (`plfp`) is
   additive in the atoms (`OrClosure.lean`). `TorchOrdered` lets a torch be read
   with the later torches pinned off, so it is the NOR of the levers and earlier
   torches that power its block on their own; the output is the OR of the atoms
   that light it on their own. The read sets are fixed by the geometry, not by
   the input, so masks give an abstract gate trace (`BuildL`).
2. *Counting.* The `d` distinct torch functions of the trace need `d` torches and
   `d` distinct support blocks (one block shows one value). Every lever is a
   block. With `n ≥ 1` some lever has a support block, so `max 1 d` blocks.
3. *Wires.* An output on dust or a repeater is a wire cell. A torch block powered
   by two different torches on their own has at most one of them below it; the
   other reaches it through dust or a repeater (`wire_of_far_torch`). Otherwise the
   trace is wire-free and every output is a torch function.
4. `bound_of_trace` turns this into the bound.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-! ## Hypotheses on the layout -/

/-- `ls` lists every switch of `w`, and only switches. -/
structure LeverList (w : World) (ls : List Pos) : Prop where
  all : ∀ p a, w p = .switch a → p ∈ ls
  switch : ∀ p ∈ ls, ∃ a, w p = .switch a

/-- Torches and levers hang on solid blocks (Minecraft drops them otherwise). -/
structure Attached (w : World) : Prop where
  torch : ∀ p a, w p = .torch a → w (p.step a.dir) = .solid
  switch : ∀ p a, w p = .switch a → w (p.step a.dir) = .solid

/-- Each lever reads one of the `n` bits of the input case. -/
def LeverBits (n : Nat) (ls : List Pos) (enc : Nat → Pos → Bool) : Prop :=
  ∀ p ∈ ls, ∃ k, k < n ∧ ∀ x, enc x p = x.testBit k

/-- What an output cell shows: dust by a positive level, a torch or repeater by its output. -/
def obsAt (w : World) (o : Pos) (s : State) : Bool :=
  if (w o).isDust then decide (s.level o > 0) else s.lit o

/-- Outputs are read on dust, a repeater or a torch. -/
def OutCell (w : World) (o : Pos) : Prop :=
  w o = .dust ∨ (∃ d, w o = .repeater d) ∨ (∃ a, w o = .torch a)

/-- Non-air blocks among `cells`. -/
def blocks (w : World) (cells : List Pos) : Nat := (cells.filter fun p => w p != .air).length

/-- The block a torch hangs on. -/
def supp (w : World) (t : Pos) : Pos :=
  match w t with
  | .torch a => t.step a.dir
  | _ => t

variable {w : World}

theorem additive_obsAt (o : Pos) : Additive (obsAt w o) := by
  unfold obsAt
  cases (w o).isDust
  · exact additive_lit o
  · exact additive_pos o

/-! ## Torches are NORs and outputs ORs of atoms -/

section Trace

variable {cells ts ls : List Pos}

/-- Lever `p` alone powers block `s` in the least cut state. -/
def RL (w : World) (ts cells : List Pos) (s p : Pos) : Bool :=
  blockPowered w (plfp w ts boff cells (delta p)) s

/-- Torch `u` alone (pinned on) powers block `s` in the least cut state. -/
def RT (w : World) (ts cells : List Pos) (s u : Pos) : Bool :=
  blockPowered w (plfp w ts (delta u) cells boff) s

/-- The least cut state with the torches pinned to the values of a settled state is settled. -/
theorem plfp_settled (hfin : FiniteWorld w cells) (htl : TorchList w ts) (hord : TorchOrdered w ts)
    {i : Pos → Bool} {s : State} (hs : Settled w s i) :
    Settled w (plfp w ts s.lit cells i) i := by
  have hL : CutSettled w ts i s.lit (plfp w ts s.lit cells i) :=
    plfp_cutSettled hfin htl.all htl.gate i
  apply (settled_iff_cut (C := ts)).2
  refine ⟨cutSettled_congr (fun c hc => (hL.1 c hc).symm) hL, fun c hc => ?_⟩
  obtain ⟨pre, post, he⟩ := List.append_of_mem hc
  have h := hord pre c post he i s.lit s.lit s _ (fun _ _ => rfl) (cut_of_settled hs) hL
  rw [← h, ← (settled_iff.1 hs).1 c, hL.1 c hc]

theorem onList_pre_any {pre ts : List Pos} (hsub : ∀ u ∈ pre, u ∈ ts) (τ g : Pos → Bool) :
    (ts.any fun u => onList pre τ u && g u) = pre.any fun u => τ u && g u := by
  apply Bool.eq_iff_iff.2
  simp only [List.any_eq_true, Bool.and_eq_true, onList, decide_eq_true_eq]
  constructor
  · rintro ⟨u, -, ⟨q, hq, hτ, rfl⟩, hg⟩
    exact ⟨u, hq, hτ, hg⟩
  · rintro ⟨u, hu, hτ, hg⟩
    exact ⟨u, hsub u hu, ⟨u, hu, hτ, rfl⟩, hg⟩

/--
**A torch is the NOR of its read set.** In a settled state, a torch `t` listed
after `pre` is lit iff no lever that is on, and no torch of `pre` that is lit,
powers its block on its own in the least cut state.
-/
theorem torch_nor (hfin : FiniteWorld w cells) (htl : TorchList w ts) (hord : TorchOrdered w ts)
    (hll : LeverList w ls) {i : Pos → Bool} {s : State} (hs : Settled w s i)
    {pre post : List Pos} {t : Pos} (he : ts = pre ++ t :: post) {a : Attach} (ha : w t = .torch a) :
    s.lit t = !((ls.any fun p => i p && RL w ts cells (t.step a.dir) p) ||
      (pre.any fun u => s.lit u && RT w ts cells (t.step a.dir) u)) := by
  let σ' := onList pre s.lit
  have hL : CutSettled w ts i σ' (plfp w ts σ' cells i) := plfp_cutSettled hfin htl.all htl.gate i
  have h := hord pre t post he i s.lit σ' s _ (fun h hh => (onList_self hh).symm)
    (cut_of_settled hs) hL
  rw [(settled_iff.1 hs).1 t, h]
  simp only [gateTarget, ha]
  congr 1
  rw [plfp_atoms' htl.all cells (additive_blockPowered _) hll.all i σ']
  congr 1
  exact onList_pre_any (fun u hu => by rw [he]; simp [hu]) s.lit _

/-- **An output is the OR of its read set**, over every lever and torch. -/
theorem output_or (hfin : FiniteWorld w cells) (htl : TorchList w ts) (hord : TorchOrdered w ts)
    (hll : LeverList w ls) {o : Pos} {enc : Nat → Pos → Bool} {f : Nat → Bool}
    (himp : ImplementsAll w enc (obsAt w o) f) {x : Nat} {s : State} (hs : Settled w s (enc x)) :
    f x = ((ls.any fun p => enc x p && obsAt w o (plfp w ts boff cells (delta p))) ||
      (ts.any fun u => s.lit u && obsAt w o (plfp w ts (delta u) cells boff))) := by
  rw [← (himp x).2 _ (plfp_settled hfin htl hord hs)]
  exact plfp_atoms' htl.all cells (additive_obsAt o) hll.all _ _

/-! ## A torch powering a block it is not under needs a wire -/

theorem plfp_lit_torch (htl : TorchList w ts) {u q : Pos} (hq : q ∈ ts)
    (h : (plfp w ts (delta u) cells boff).lit q = true) : q = u := by
  unfold plfp at h
  generalize 16 * cells.length = N at h
  cases N with
  | zero => simp [piter, bot] at h
  | succ N =>
    simp only [piter, pstep, hq, ite_true, delta, decide_eq_true_eq] at h
    exact h

theorem plfp_lit_switch (htl : TorchList w ts) {u q : Pos} {e : Attach} (hq : w q = .switch e)
    (h : (plfp w ts (delta u) cells boff).lit q = true) : False := by
  have hq' : q ∉ ts := fun hm => by
    have := htl.torch q hm
    simp [hq, Block.isTorch] at this
  unfold plfp at h
  generalize 16 * cells.length = N at h
  cases N with
  | zero => simp [piter, bot] at h
  | succ N =>
    simp only [piter, pstep, hq', ite_false, gateTarget, hq, boff] at h
    exact Bool.false_ne_true h

/-- A wire cell: dust or a repeater. -/
def IsWire (w : World) (q : Pos) : Prop := w q = .dust ∨ ∃ d, w q = .repeater d

/--
**A far torch needs a wire.** If torch `u` alone powers block `x` but is not the
cell under `x`, the world has a dust or repeater cell.
-/
theorem wire_of_far_torch (htl : TorchList w ts) {x u : Pos} (h : RT w ts cells x u = true)
    (hfar : u ≠ x.step .down) : ∃ q, IsWire w q := by
  unfold RT at h
  simp only [blockPowered, Bool.or_eq_true] at h
  rcases h with h | h
  · simp only [strongPowered, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true,
      beq_iff_eq] at h
    obtain ⟨-, (⟨ht, hl⟩ | ⟨d, -, hr, -⟩) | ⟨e, -, hsw, hl⟩⟩ := h
    · exact absurd (plfp_lit_torch htl (htl.all _ ht) hl).symm hfar
    · exact ⟨_, Or.inr ⟨d, hr⟩⟩
    · exact (plfp_lit_switch htl hsw hl).elim
  · simp only [dustPowered, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true] at h
    obtain ⟨-, ⟨hd, -⟩ | ⟨d, -, hp, -⟩⟩ := h
    · exact ⟨_, Or.inl (by cases hq : w (x.step .up) <;> simp_all [Block.isDust])⟩
    · simp only [points, Bool.and_eq_true] at hp
      exact ⟨_, Or.inl (by cases hq : w (x.step4 d) <;> simp_all [Block.isDust])⟩

end Trace

/-! ## List helpers -/

theorem nodup_map_of_factor {α β γ : Type} {l : List α} {f : α → β} {g : α → γ}
    (hg : (l.map g).Nodup) (h : ∀ a ∈ l, ∀ b ∈ l, f a = f b → g a = g b) : (l.map f).Nodup := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.nodup_cons, List.mem_map] at hg ⊢
    refine ⟨?_, ih hg.2 fun x hx y hy => h x (by simp [hx]) y (by simp [hy])⟩
    rintro ⟨b, hb, hfb⟩
    exact hg.1 ⟨b, hb, (h b (by simp [hb]) a (by simp) hfb)⟩

theorem length_le_one_of_eq {α : Type} {l : List α} (hn : l.Nodup) (h : ∀ a ∈ l, ∀ b ∈ l, a = b) :
    l.length ≤ 1 := by
  match l, hn, h with
  | [], _, _ => simp
  | [_], _, _ => simp
  | a :: b :: _, hn, h =>
    have := h a (by simp) b (by simp)
    subst this
    simp at hn

/-! ## The bound -/

section Main

variable {cells ts ls : List Pos} {n : Nat} {enc : Nat → Pos → Bool}

theorem torch_attach (htl : TorchList w ts) {t : Pos} (ht : t ∈ ts) : ∃ a, w t = .torch a := by
  have := htl.torch t ht
  cases h : w t <;> simp_all [Block.isTorch]

theorem supp_eq {t : Pos} {a : Attach} (h : w t = .torch a) : supp w t = t.step a.dir := by
  simp [supp, h]

/--
**Block lower bound.** Under the hypotheses of the module docstring, the number of
non-air blocks is at least `blockBound n fs fuel`, where `fs` are the outputs'
truth-table masks.
-/
theorem block_bound_sound (hfin : FiniteWorld w cells) (htl : TorchList w ts) (htn : ts.Nodup)
    (hord : TorchOrdered w ts) (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n)
    (hn : 1 ≤ n) (hatt : Attached w) (henc : LeverBits n ls enc)
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2)
    (fuel : Nat) :
    blockBound n (outs.map fun of => toMask of.2 (2 ^ n)) fuel ≤ blocks w cells := by
  classical
  let sel : Nat → State := fun x => Classical.choose (hex x)
  have hsel : ∀ x, Settled w (sel x) (enc x) := fun x => Classical.choose_spec (hex x)
  let mk : Pos → Nat := fun t => toMask (fun x => (sel x).lit t) (2 ^ n)
  have hmk : ∀ t ∈ ts, mk t < numMasks n := fun t _ => toMask_lt_numMasks n _
  have hlev : ∀ p ∈ ls, toMask (fun x => enc x p) (2 ^ n) ∈ inputMasks n := by
    intro p hp
    obtain ⟨k, hk, hx⟩ := henc p hp
    rw [toMask_congr (ψ := fun x => x.testBit k) (fun x _ => hx x)]
    exact List.mem_map.2 ⟨k, List.mem_range.2 hk, rfl⟩
  -- The OR over levers of a read set, as masks.
  have hlevOr : ∀ (c : Pos → Bool), ∃ selIn : List Nat, (∀ g ∈ selIn, g ∈ inputMasks n) ∧
      toMask (fun x => ls.any fun p => enc x p && c p) (2 ^ n) = orOf selIn := by
    intro c
    refine ⟨(ls.filter c).map fun p => toMask (fun x => enc x p) (2 ^ n), ?_, ?_⟩
    · intro g hg
      obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hg
      exact hlev p (List.mem_filter.1 hp).1
    · rw [← toMask_any]
      congr 1; funext x; congr 1; funext p; exact Bool.and_comm _ _
  -- The OR over torches of a read set, as masks.
  have htorOr : ∀ (l : List Pos) (c : Pos → Bool),
      toMask (fun x => l.any fun u => (sel x).lit u && c u) (2 ^ n) = orOf ((l.filter c).map mk) := by
    intro l c
    rw [← toMask_any]
    congr 1; funext x; congr 1; funext u; exact Bool.and_comm _ _
  -- Torch masks: the trace.
  have hstep : ∀ pre t post, ts = pre ++ t :: post → ∃ selIn : List Nat,
      (∀ g ∈ selIn, g ∈ inputMasks n) ∧
      mk t = fullMask n ^^^ (orOf selIn ||| orOf ((pre.filter (RT w ts cells (supp w t))).map mk)) := by
    intro pre t post he
    obtain ⟨a, ha⟩ := torch_attach htl (t := t) (by rw [he]; simp)
    obtain ⟨selIn, hIn, hOr⟩ := hlevOr (RL w ts cells (supp w t))
    refine ⟨selIn, hIn, ?_⟩
    have hx : ∀ x, (sel x).lit t = !((ls.any fun p => enc x p && RL w ts cells (supp w t) p) ||
        (pre.any fun u => (sel x).lit u && RT w ts cells (supp w t) u)) := by
      intro x
      rw [supp_eq ha]
      exact torch_nor hfin htl hord hll (hsel x) he ha
    show toMask (fun x => (sel x).lit t) (2 ^ n) = _
    rw [show (fun x => (sel x).lit t) = _ from funext hx, toMask_not, toMask_or, hOr, htorOr]
  have hbuild : BuildL n mk false ts := by
    intro pre t post he
    obtain ⟨selIn, hIn, heq⟩ := hstep pre t post he
    refine ⟨selIn, _, hIn, ?_, by simp, heq⟩
    intro g hg
    obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hg
    exact List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩
  let S := setOfL mk ts
  let d := dcnt mk ts
  have hS : S ∈ lvl n d := buildL_lvl ts hbuild hmk
  let fs := outs.map fun of => toMask of.2 (2 ^ n)
  -- Every output mask is an OR of inputs and torch masks.
  have hcovf : ∀ f ∈ fs, (closure n S).testBit f = true := by
    intro f hf
    obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 hf
    have himp := (hout _ hof).2
    obtain ⟨selIn, hIn, hOr⟩ := hlevOr (fun p => obsAt w o (plfp w ts boff cells (delta p)))
    have hx : ∀ x, φ x = ((ls.any fun p => enc x p && obsAt w o (plfp w ts boff cells (delta p))) ||
        (ts.any fun u => (sel x).lit u && obsAt w o (plfp w ts (delta u) cells boff))) :=
      fun x => output_or hfin htl hord hll himp (hsel x)
    show (closure n S).testBit (toMask φ (2 ^ n)) = true
    rw [show φ = _ from funext hx, toMask_or, hOr, htorOr, ← orOf_append]
    apply cloOf_orOf
    · intro g hg
      rcases List.mem_append.1 hg with hg | hg
      · exact inputMasks_lt n g hg
      · exact members_lt n _ g hg
    · intro g hg
      rcases List.mem_append.1 hg with hg | hg
      · exact List.mem_append_left _ (hIn g hg)
      · apply List.mem_append_right
        obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hg
        exact members_of_setOfL hmk (List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩)
  have hcov : coversAt n fs d = true := by
    simp only [coversAt, List.any_eq_true, List.all_eq_true]
    exact ⟨S, hS, hcovf⟩
  -- Representatives, their support blocks, and the solid blocks.
  obtain ⟨reps, hrsub, hrnd, hrlen, -⟩ := reps_exist mk ts
  have hsame : ∀ a ∈ reps, ∀ b ∈ reps, supp w a = supp w b → mk a = mk b := by
    intro r₁ h₁ r₂ h₂ hs
    obtain ⟨a₁, ha₁⟩ := torch_attach htl (hrsub.subset h₁)
    obtain ⟨a₂, ha₂⟩ := torch_attach htl (hrsub.subset h₂)
    show toMask _ _ = toMask _ _
    congr 1; funext x
    rw [(settled_iff.1 (hsel x)).1 r₁, (settled_iff.1 (hsel x)).1 r₂]
    simp only [gateTarget, ha₁, ha₂]
    rw [← supp_eq ha₁, ← supp_eq ha₂, hs]
  have hsupnd : (reps.map (supp w)).Nodup := nodup_map_of_factor hrnd hsame
  have hsupsolid : ∀ q ∈ reps.map (supp w), w q = .solid := by
    intro q hq
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hq
    obtain ⟨a, ha⟩ := torch_attach htl (hrsub.subset hr)
    rw [supp_eq ha]
    exact hatt.torch r a ha
  obtain ⟨p₀, hp₀⟩ : ∃ p, p ∈ ls := by
    cases ls with
    | nil => simp at hlen; omega
    | cons p _ => exact ⟨p, List.mem_cons_self ..⟩
  obtain ⟨a₀, ha₀⟩ := hll.switch p₀ hp₀
  let sols : List Pos := if reps = [] then [p₀.step a₀.dir] else reps.map (supp w)
  have hsolnd : sols.Nodup := by
    simp only [sols]; split
    · simp
    · exact hsupnd
  have hsolid : ∀ q ∈ sols, w q = .solid := by
    intro q hq
    simp only [sols] at hq; split at hq
    · simp at hq; subst hq; exact hatt.switch p₀ a₀ ha₀
    · exact hsupsolid q hq
  have hsollen : max 1 d ≤ sols.length := by
    simp only [sols]; split
    · next h => simp [h] at hrlen; simp; omega
    · next h =>
      simp only [List.length_map]
      have : reps.length ≠ 0 := fun h0 => h (List.length_eq_zero_iff.1 h0)
      omega
  -- Wires.
  obtain ⟨wires, hwnd, hwire, hwz⟩ : ∃ wires : List Pos, wires.Nodup ∧ (∀ q ∈ wires, IsWire w q) ∧
      (wires.length = 0 → (lvlWF n d).any (fun S => fs.all fun f => S.testBit f) = true) := by
    by_cases hW : (∃ of ∈ outs, ∀ a, w of.1 ≠ .torch a) ∨
        (∃ pre t post, ts = pre ++ t :: post ∧ ∃ u₁ ∈ pre, ∃ u₂ ∈ pre, u₁ ≠ u₂ ∧
          RT w ts cells (supp w t) u₁ = true ∧ RT w ts cells (supp w t) u₂ = true)
    · obtain ⟨q, hq⟩ : ∃ q, IsWire w q := by
        rcases hW with ⟨of, hof, hnt⟩ | ⟨pre, t, post, he, u₁, -, u₂, -, hne, h₁, h₂⟩
        · rcases (hout of hof).1 with h | ⟨d, h⟩ | ⟨a, h⟩
          · exact ⟨_, Or.inl h⟩
          · exact ⟨_, Or.inr ⟨d, h⟩⟩
          · exact absurd h (hnt a)
        · by_cases hf : u₁ = (supp w t).step .down
          · exact wire_of_far_torch htl h₂ (fun e => hne (hf.trans e.symm))
          · exact wire_of_far_torch htl h₁ hf
      exact ⟨[q], by simp, by simpa using hq, by simp⟩
    · refine ⟨[], by simp, by simp, fun _ => ?_⟩
      have hb : BuildL n mk true ts := by
        intro pre t post he
        obtain ⟨selIn, hIn, heq⟩ := hstep pre t post he
        refine ⟨selIn, _, hIn, ?_, fun _ => ?_, heq⟩
        · intro g hg
          obtain ⟨u, hu, rfl⟩ := List.mem_map.1 hg
          exact List.mem_map.2 ⟨u, (List.mem_filter.1 hu).1, rfl⟩
        · rw [List.length_map]
          have hpre : pre.Nodup := (List.sublist_append_left pre (t :: post)).nodup (he ▸ htn)
          apply length_le_one_of_eq (hpre.filter _)
          intro u₁ h₁ u₂ h₂
          apply Classical.byContradiction
          intro hne
          exact hW (Or.inr ⟨pre, t, post, he, u₁, (List.mem_filter.1 h₁).1, u₂,
            (List.mem_filter.1 h₂).1, hne, by simpa using (List.mem_filter.1 h₁).2,
            by simpa using (List.mem_filter.1 h₂).2⟩)
      have hSWF : S ∈ lvlWF n d := buildL_lvlWF ts hb hmk
      simp only [List.any_eq_true, List.all_eq_true]
      refine ⟨S, hSWF, fun f hf => ?_⟩
      obtain ⟨⟨o, φ⟩, hof, rfl⟩ := List.mem_map.1 hf
      obtain ⟨a, ha⟩ : ∃ a, w o = .torch a := by
        apply Classical.byContradiction
        intro hno
        exact hW (Or.inl ⟨(o, φ), hof, fun a h => hno ⟨a, h⟩⟩)
      have ho : o ∈ ts := htl.all o (by simp [ha, Block.isTorch])
      have hφ : toMask φ (2 ^ n) = mk o := by
        congr 1; funext x
        have h := ((hout _ hof).2 x).2 _ (hsel x)
        simp only at h
        rw [← h]
        simp [obsAt, ha, Block.isDust]
      show (setOfL mk ts).testBit (toMask φ (2 ^ n)) = true
      rw [hφ, testBit_setOfL]
      exact List.any_eq_true.2 ⟨o, ho, by simp⟩
  -- Count the blocks.
  let L := ls ++ ts ++ sols ++ wires
  have hkind : ∀ p ∈ L, w p ≠ .air ∧ ((∃ a, w p = .switch a) ∧ p ∈ ls ∨ (∃ a, w p = .torch a) ∧ p ∈ ts ∨
      w p = .solid ∧ p ∈ sols ∨ IsWire w p ∧ p ∈ wires) := by
    intro p hp
    simp only [L, List.mem_append] at hp
    rcases hp with ((hp | hp) | hp) | hp
    · obtain ⟨a, ha⟩ := hll.switch p hp
      exact ⟨by simp [ha], Or.inl ⟨⟨a, ha⟩, hp⟩⟩
    · obtain ⟨a, ha⟩ := torch_attach htl hp
      exact ⟨by simp [ha], Or.inr (Or.inl ⟨⟨a, ha⟩, hp⟩)⟩
    · have := hsolid p hp
      exact ⟨by simp [this], Or.inr (Or.inr (Or.inl ⟨this, hp⟩))⟩
    · have := hwire p hp
      refine ⟨?_, Or.inr (Or.inr (Or.inr ⟨this, hp⟩))⟩
      rcases this with h | ⟨d, h⟩ <;> simp [h]
  have hLnd : L.Nodup := by
    simp only [L, List.nodup_append]
    refine ⟨⟨⟨hln, htn, ?_⟩, hsolnd, ?_⟩, hwnd, ?_⟩
    · intro a ha b hb hab; subst hab
      obtain ⟨x, hx⟩ := hll.switch a ha
      obtain ⟨y, hy⟩ := torch_attach htl hb
      rw [hx] at hy; cases hy
    · intro a ha b hb hab; subst hab
      have := hsolid a hb
      rcases List.mem_append.1 ha with ha | ha
      · obtain ⟨x, hx⟩ := hll.switch a ha; rw [hx] at this; cases this
      · obtain ⟨y, hy⟩ := torch_attach htl ha; rw [hy] at this; cases this
    · intro a ha b hb hab; subst hab
      have hw' := hwire a hb
      have hnw : ¬ IsWire w a := by
        rcases List.mem_append.1 ha with ha | ha
        · rcases List.mem_append.1 ha with ha | ha
          · obtain ⟨x, hx⟩ := hll.switch a ha
            rintro (h | ⟨d, h⟩) <;> rw [hx] at h <;> cases h
          · obtain ⟨y, hy⟩ := torch_attach htl ha
            rintro (h | ⟨d, h⟩) <;> rw [hy] at h <;> cases h
        · have := hsolid a ha
          rintro (h | ⟨d, h⟩) <;> rw [this] at h <;> cases h
      exact hnw hw'
  have hLsub : L ⊆ cells.filter fun p => w p != .air := by
    intro p hp
    have hna := (hkind p hp).1
    simp only [List.mem_filter, bne_iff_ne, ne_eq]
    refine ⟨?_, hna⟩
    apply Classical.byContradiction
    intro hc
    exact hna (hfin p hc)
  have hcount := hLnd.length_le_of_subset hLsub
  have hL : L.length = n + ts.length + sols.length + wires.length := by
    simp [L, hlen]; omega
  have hk : d ≤ ts.length := by
    have := hrsub.length_le
    show dcnt mk ts ≤ ts.length
    omega
  have := bound_of_trace (fs := fs) fuel hcov hk hsollen hwz
  unfold blocks
  show blockBound n fs fuel ≤ _
  omega

/-- **Staged layouts.** The ordering hypothesis follows from `Staged` (the
combinational hypothesis of G1): sort the torches by stage. -/
theorem block_bound_staged (hfin : FiniteWorld w cells) {i0 : Pos → Bool} {stage : Pos → Nat}
    (hst : Staged w i0 stage) (htl : TorchList w ts) (htn : ts.Nodup)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n)
    (hn : 1 ≤ n) (hatt : Attached w) (henc : LeverBits n ls enc)
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2)
    (fuel : Nat) :
    blockBound n (outs.map fun of => toMask of.2 (2 ^ n)) fuel ≤ blocks w cells := by
  let ts' := ts.mergeSort (fun a b => decide (stage a ≤ stage b))
  have hperm : ts'.Perm ts := List.mergeSort_perm ts _
  have htl' : TorchList w ts' :=
    ⟨fun p hp => hperm.mem_iff.2 (htl.all p hp), fun t ht => htl.torch t (hperm.mem_iff.1 ht)⟩
  have hord : TorchOrdered w ts' := torchOrdered_of_staged hst htl'.gate (stage_sorted stage ts)
  exact block_bound_sound hfin htl' (hperm.nodup_iff.2 htn) hord hll hln hlen hn hatt henc hex
    outs hout fuel

/-! ## Instances (the bound value by kernel evaluation) -/

/-- Truth tables of two-input functions: `a` is bit 0 and `b` bit 1 of the case. -/
def fAnd2 (x : Nat) : Bool := x.testBit 0 && x.testBit 1
def fNand2 (x : Nat) : Bool := !(x.testBit 0 && x.testBit 1)
def fXor2 (x : Nat) : Bool := x.testBit 0 ^^ x.testBit 1
def fXnor2 (x : Nat) : Bool := !(x.testBit 0 ^^ x.testBit 1)

theorem blockBound_and2 : blockBound 2 [toMask fAnd2 (2 ^ 2)] 4 = 9 := by decide +kernel
theorem blockBound_nand2 : blockBound 2 [toMask fNand2 (2 ^ 2)] 4 = 7 := by decide +kernel
theorem blockBound_xor2 : blockBound 2 [toMask fXor2 (2 ^ 2)] 4 = 9 := by decide +kernel
theorem blockBound_xnor2 : blockBound 2 [toMask fXnor2 (2 ^ 2)] 5 = 11 := by decide +kernel
theorem blockBound_half_adder :
    blockBound 2 [toMask fXor2 (2 ^ 2), toMask fAnd2 (2 ^ 2)] 5 = 11 := by decide +kernel

/--
**AND of two levers needs nine blocks.** Any finite staged S0 layout with one lever
per input, torches and levers on blocks, that shows `a ∧ b` on a dust, repeater or
torch cell in every settled state has at least 9 non-air blocks (2 levers, 3
torches, 3 blocks under them, 1 dust or repeater).
-/
theorem and2_needs_nine_blocks (hfin : FiniteWorld w cells) {i0 : Pos → Bool}
    {stage : Pos → Nat} (hst : Staged w i0 stage) (htl : TorchList w ts) (htn : ts.Nodup)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = 2) (hatt : Attached w)
    (henc : LeverBits 2 ls enc) (hex : ∀ x, ∃ s, Settled w s (enc x)) {o : Pos}
    (ho : OutCell w o) (himp : ImplementsAll w enc (obsAt w o) fAnd2) :
    9 ≤ blocks w cells := by
  have := block_bound_staged hfin hst htl htn hll hln hlen (by decide) hatt henc hex [(o, fAnd2)]
    (by simpa using ⟨ho, himp⟩) 4
  simp only [List.map_cons, List.map_nil] at this
  rwa [blockBound_and2] at this

/-- **XOR of two levers needs nine blocks**, under the same hypotheses. -/
theorem xor2_needs_nine_blocks (hfin : FiniteWorld w cells) {i0 : Pos → Bool}
    {stage : Pos → Nat} (hst : Staged w i0 stage) (htl : TorchList w ts) (htn : ts.Nodup)
    (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = 2) (hatt : Attached w)
    (henc : LeverBits 2 ls enc) (hex : ∀ x, ∃ s, Settled w s (enc x)) {o : Pos}
    (ho : OutCell w o) (himp : ImplementsAll w enc (obsAt w o) fXor2) :
    9 ≤ blocks w cells := by
  have := block_bound_staged hfin hst htl htn hll hln hlen (by decide) hatt henc hex [(o, fXor2)]
    (by simpa using ⟨ho, himp⟩) 4
  simp only [List.map_cons, List.map_nil] at this
  rwa [blockBound_xor2] at this

end Main

end RedstoneFormal.Domain
