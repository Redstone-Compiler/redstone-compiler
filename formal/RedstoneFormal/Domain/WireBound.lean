import RedstoneFormal.Domain.SupportBound
import RedstoneFormal.Domain.Locality

/-!
# Domain theory: a wiring lower bound (`docs/wire_lower_bound.md`)

The block bounds so far (`BlockBound.lean`, `SupportBound.lean`) count levers, distinct torch
functions and their supports. They do not see wiring: on the real layouts of
`docs/real_circuit_census.md` 75–90 % of the blocks are dust, support solids and transport
repeaters. With the pins at fixed positions wiring is forced by geometry: a signal has to
travel from a lever to every output that depends on it. This file proves that on S0.

**1. Dependency ⇒ chain (`dependency_closed`, `dependency_wconn`, `dependency_sconn`,
`dependency_fconn`).** Let `a`, `b` be settled states of a finite staged world for the lever
inputs `i`, `j`, and let an output cell `o` show different values in `a` and `b`. Then some
lever `ℓ` with `i ℓ ≠ j ℓ` is joined to `o` by a chain of **non-air cells in which consecutive
cells share a face** (chain step = Manhattan distance 1) **and no two consecutive cells are
both solid blocks** (`SConn`; `FConn` forgets the second condition), provided dust stands on a
non-air cell (`DustBased`, implied by `DustOnSolid`). Without any placement hypothesis the
chain may also step between two dust cells one sideways and one down (`WConn`, step ≤ 2).

Proof. A cell's rule reads the *state* only at components it reaches through non-air cells:
directly (distance 1), through the solid block it hangs on or reads (two face steps), or, for
dust, at the dust up a stair (through the solid stair block) and down a stair (through its own
support). So if a set `S` of cells is closed under these steps (`Closed`), a cell of `S` reads
the state only inside `S` and a cell outside only outside (`cellSettled_agree`). None of these
steps joins two solid blocks: a solid block has no rule and is only read by, or powered by,
a component. Gluing `a` on
`S` with `b` elsewhere is therefore settled for the glued input (`settled_glue`). Take for `S`
the chain component of `o`. If no differing lever were in `S`, the glued input would show
every lever as `j` does, so by uniqueness (`settled_unique`, needs `Staged` and finiteness) the
glued state would agree with `b` on `o`, while it is `a` on `o`.

The world is never restricted, so no read *radius* enters: the radius 4 of `Locality.lean`
bounds what a rule reads of the world, and here only the state matters.

**2. Counting (`fconn_dist`, `fconn_span`, `steiner_bound`).** The chain component of a
terminal contains a set grown one face-adjacent cell at a time (`Grown`, a polycube `Poly`)
that contains every terminal joined to it. A polycube of `m` cells lies in a box whose three
side lengths sum to at most `m - 1` (`Poly.box`: one new cell extends one side by at most 1).
Hence, for terminals in one chain component,

    blocks ≥ (x extent) + (y extent) + (z extent) + 1        (`fconn_span`, the half-perimeter bound)

and for two terminals `blocks ≥ dist1 p q + 1` (`fconn_dist`). `steiner_bound` is the general
form: the blocks contain a polycube through all terminals, so any lower bound on the size of
such a polycube (rectilinear Steiner tree length + 1) is a lower bound on the blocks.

**3. Levers and functions (`lever_sconn`, `lever_fconn`).** If the world implements `f` at `o`
(`ImplementsAll`), `f` depends on bit `k` (`DependsOn`) and `ℓ` is the only lever that reads
bit `k`, then `SConn w ℓ o`.

**What is not here.** Supports are not counted on top of the chain: the chain itself may run
through support solids, and in the diagonal direction the bound is attained
(`Spec.WireTight.tight_blocks` in `SpecWire.lean`: a lever, a torch staircase and `dist1 + 1`
blocks), so no
support-aware constant holds for the Manhattan distance. A larger constant for horizontal
runs needs the chain of *components* (which block reads which) and is future work.

No `sorry`, no `native_decide`, no axioms beyond `propext`, `Classical.choice`, `Quot.sound`.
-/

namespace RedstoneFormal.Domain.Wire

open RedstoneFormal.Physics RedstoneFormal.Domain

/-! ## Chain steps -/

/-- Two non-air cells that share a face. -/
def Link (w : World) (p q : Pos) : Prop :=
  w p ≠ .air ∧ w q ≠ .air ∧ ∃ e : Dir6, q = p.step e

/-- A signal step: two non-air cells that share a face, not both solid blocks (a solid block
neither reads nor powers a solid block). -/
def SLink (w : World) (p q : Pos) : Prop :=
  Link w p q ∧ (w p ≠ .solid ∨ w q ≠ .solid)

/-- Two dust cells one step sideways and one step down from each other (a stair). -/
def Diag (w : World) (p q : Pos) : Prop :=
  w p = .dust ∧ w q = .dust ∧
    ∃ d : Dir4, q = (p.step4 d).step .down ∨ p = (q.step4 d).step .down

/-- Chains whose steps are face steps between non-air cells (used for counting). -/
inductive FConn (w : World) (p : Pos) : Pos → Prop
  | refl : FConn w p p
  | step {q r : Pos} : FConn w p q → Link w q r → FConn w p r

/-- Signal chains: face steps between non-air cells, never from a solid block to a solid block. -/
inductive SConn (w : World) (p : Pos) : Pos → Prop
  | refl : SConn w p p
  | step {q r : Pos} : SConn w p q → SLink w q r → SConn w p r

/-- Signal chains that may also take dust stair steps (no placement hypothesis). -/
inductive WConn (w : World) (p : Pos) : Pos → Prop
  | refl : WConn w p p
  | link {q r : Pos} : WConn w p q → SLink w q r → WConn w p r
  | diag {q r : Pos} : WConn w p q → Diag w q r → WConn w p r

theorem step_opposite (p : Pos) (e : Dir6) : (p.step e).step e.opposite = p := by
  cases p; cases e <;> simp [Pos.step, Dir6.opposite] <;> omega

theorem step4_eq (p : Pos) (d : Dir4) : p.step4 d = p.step d.toDir6 := rfl

theorem step4_down (p : Pos) (d : Dir4) : (p.step4 d).step .down = (p.step .down).step4 d := by
  cases p; cases d <;> rfl

theorem Link.symm {w : World} {p q : Pos} (h : Link w p q) : Link w q p := by
  obtain ⟨hp, hq, e, he⟩ := h
  exact ⟨hq, hp, e.opposite, by rw [he, step_opposite]⟩

theorem SLink.symm {w : World} {p q : Pos} (h : SLink w p q) : SLink w q p :=
  ⟨h.1.symm, h.2.symm⟩

theorem Diag.symm {w : World} {p q : Pos} (h : Diag w p q) : Diag w q p := by
  obtain ⟨hp, hq, d, he⟩ := h
  exact ⟨hq, hp, d, he.symm⟩

theorem link_step {w : World} {p : Pos} {e : Dir6} (hp : w p ≠ .air) (hq : w (p.step e) ≠ .air) :
    Link w p (p.step e) := ⟨hp, hq, e, rfl⟩

theorem FConn.trans {w : World} {p q r : Pos} (h₁ : FConn w p q) (h₂ : FConn w q r) :
    FConn w p r := by
  induction h₂ with
  | refl => exact h₁
  | step _ l ih => exact .step ih l

theorem FConn.of_link {w : World} {p q : Pos} (l : Link w p q) : FConn w p q := .step .refl l

theorem FConn.symm {w : World} {p q : Pos} (h : FConn w p q) : FConn w q p := by
  induction h with
  | refl => exact .refl
  | step _ l ih => exact (FConn.of_link l.symm).trans ih

/-- A face step to a non-air neighbour. -/
theorem fconn_step {w : World} {p : Pos} {e : Dir6} (hp : w p ≠ .air) (hq : w (p.step e) ≠ .air) :
    FConn w p (p.step e) := .of_link (link_step hp hq)

theorem SConn.trans {w : World} {p q r : Pos} (h₁ : SConn w p q) (h₂ : SConn w q r) :
    SConn w p r := by
  induction h₂ with
  | refl => exact h₁
  | step _ l ih => exact .step ih l

theorem SConn.symm {w : World} {p q : Pos} (h : SConn w p q) : SConn w q p := by
  induction h with
  | refl => exact .refl
  | step _ l ih => exact (SConn.step .refl l.symm).trans ih

/-- A signal chain is a face chain. -/
theorem SConn.fconn {w : World} {p q : Pos} (h : SConn w p q) : FConn w p q := by
  induction h with
  | refl => exact .refl
  | step _ l ih => exact .step ih l.1

theorem WConn.trans {w : World} {p q r : Pos} (h₁ : WConn w p q) (h₂ : WConn w q r) :
    WConn w p r := by
  induction h₂ with
  | refl => exact h₁
  | link _ l ih => exact .link ih l
  | diag _ l ih => exact .diag ih l

theorem WConn.symm {w : World} {p q : Pos} (h : WConn w p q) : WConn w q p := by
  induction h with
  | refl => exact .refl
  | link _ l ih => exact (WConn.link .refl l.symm).trans ih
  | diag _ l ih => exact (WConn.diag .refl l.symm).trans ih

theorem SConn.wconn {w : World} {p q : Pos} (h : SConn w p q) : WConn w p q := by
  induction h with
  | refl => exact .refl
  | step _ l ih => exact .link ih l

/-- Dust stands on a non-air cell (weaker than `DustOnSolid`). -/
def DustBased (w : World) : Prop := ∀ p, w p = .dust → w (p.step .down) ≠ .air

theorem dustBased_of_dustOnSolid {w : World} (h : DustOnSolid w) : DustBased w :=
  fun p hp => by rw [h p hp]; exact fun h => by cases h

/-- With dust on non-air cells, a stair step is two signal steps through the upper dust's
support. -/
theorem Diag.sconn {w : World} (hd : DustBased w) {p q : Pos} (h : Diag w p q) : SConn w p q := by
  have key : ∀ {p q : Pos} {d : Dir4}, w p = .dust → w q = .dust → q = (p.step4 d).step .down →
      SConn w p q := by
    intro p q d hp hq he
    have hpa : w p ≠ .air := by rw [hp]; exact fun h => by cases h
    have hqa : w q ≠ .air := by rw [hq]; exact fun h => by cases h
    have hps : w p ≠ .solid := by rw [hp]; exact fun h => by cases h
    have hqs : w q ≠ .solid := by rw [hq]; exact fun h => by cases h
    have hb := hd p hp
    refine .step (.step .refl ⟨link_step hpa hb, .inl hps⟩) ⟨⟨hb, hqa, d.toDir6, ?_⟩, .inr hqs⟩
    rw [he, step4_down, step4_eq]
  obtain ⟨hp, hq, d, he | he⟩ := h
  · exact key hp hq he
  · exact (key hq hp he).symm

theorem WConn.sconn {w : World} (hd : DustBased w) {p q : Pos} (h : WConn w p q) :
    SConn w p q := by
  induction h with
  | refl => exact .refl
  | link _ l ih => exact .step ih l
  | diag _ l ih => exact ih.trans (l.sconn hd)

/-! ## A rule reads the state only inside a closed set -/

/-- `S` is a union of signal-chain components: closed under signal steps and stair steps. -/
structure Closed (w : World) (S : Pos → Prop) : Prop where
  link : ∀ p q, SLink w p q → (S p ↔ S q)
  diag : ∀ p q, Diag w p q → (S p ↔ S q)

theorem Closed.not {w : World} {S : Pos → Prop} (h : Closed w S) : Closed w (fun q => ¬ S q) :=
  ⟨fun p q l => not_congr (h.link p q l), fun p q l => not_congr (h.diag p q l)⟩

theorem closed_wconn (w : World) (o : Pos) : Closed w (WConn w o) :=
  ⟨fun _ _ l => ⟨fun h => .link h l, fun h => .link h l.symm⟩,
   fun _ _ l => ⟨fun h => .diag h l, fun h => .diag h l.symm⟩⟩

/-- The two states agree on `S`. -/
def AgreeOn (S : Pos → Prop) (a b : State) : Prop :=
  ∀ q, S q → a.lit q = b.lit q ∧ a.level q = b.level q

section Agree

variable {w : World} {S : Pos → Prop} {a b : State}

theorem Closed.step (hS : Closed w S) {p : Pos} (hp : S p) (hpa : w p ≠ .air) {e : Dir6}
    (hq : w (p.step e) ≠ .air) (hns : w p ≠ .solid ∨ w (p.step e) ≠ .solid) : S (p.step e) :=
  (hS.link _ _ ⟨link_step hpa hq, hns⟩).1 hp

theorem and_lit_agree (hab : AgreeOn S a b) {c : Bool} {q : Pos} (hc : c = true → S q) :
    (c && a.lit q) = (c && b.lit q) := by
  cases c with
  | false => rfl
  | true => simp [(hab q (hc rfl)).1]

theorem and_level_agree (hab : AgreeOn S a b) {c : Bool} {q : Pos} (hc : c = true → S q) :
    (c && decide (a.level q > 0)) = (c && decide (b.level q > 0)) := by
  cases c with
  | false => rfl
  | true => simp [(hab q (hc rfl)).2]

theorem ne_air_of_solid {x : Pos} (h : w x = .solid) : w x ≠ .air := by
  rw [h]; exact fun h => by cases h

theorem strongPowered_agree (hS : Closed w S) (hab : AgreeOn S a b) {x : Pos}
    (hx : w x = .solid → S x) : strongPowered w a x = strongPowered w b x := by
  by_cases hw : w x = .solid
  · have hxS := hx hw
    have hxa := ne_air_of_solid hw
    have h1 : ((w (x.step .down)).isTorch && a.lit (x.step .down)) =
        ((w (x.step .down)).isTorch && b.lit (x.step .down)) :=
      and_lit_agree hab (fun hc => hS.step hxS hxa (fun h => by rw [h] at hc; cases hc)
        (.inr (fun h => by rw [h] at hc; cases hc)))
    have h2 : Dir4.all.any (fun d => w (x.step4 d) == .repeater d && a.lit (x.step4 d)) =
        Dir4.all.any (fun d => w (x.step4 d) == .repeater d && b.lit (x.step4 d)) :=
      any_congr' (fun d _ => and_lit_agree hab (fun hc => by
        simp only [beq_iff_eq] at hc
        exact hS.step hxS hxa (e := d.toDir6) (fun h => by rw [step4_eq, h] at hc; cases hc)
          (.inr (fun h => by rw [step4_eq, h] at hc; cases hc))))
    have h3 : Attach.all.any (fun e =>
          w (x.step e.dir.opposite) == .switch e && a.lit (x.step e.dir.opposite)) =
        Attach.all.any (fun e =>
          w (x.step e.dir.opposite) == .switch e && b.lit (x.step e.dir.opposite)) :=
      any_congr' (fun e _ => and_lit_agree hab (fun hc => by
        simp only [beq_iff_eq] at hc
        exact hS.step hxS hxa (fun h => by rw [h] at hc; cases hc)
          (.inr (fun h => by rw [h] at hc; cases hc))))
    simp only [strongPowered, h1, h2, h3]
  · have : (w x).isSolid = false := by
      cases h : w x <;> first | rfl | exact absurd h hw
    simp [strongPowered, this]

theorem dustPowered_agree (hS : Closed w S) (hab : AgreeOn S a b) {x : Pos}
    (hx : w x = .solid → S x) : dustPowered w a x = dustPowered w b x := by
  by_cases hw : w x = .solid
  · have hxS := hx hw
    have hxa := ne_air_of_solid hw
    have h1 : ((w (x.step .up)).isDust && decide (a.level (x.step .up) > 0)) =
        ((w (x.step .up)).isDust && decide (b.level (x.step .up) > 0)) :=
      and_level_agree hab (fun hc => hS.step hxS hxa (fun h => by rw [h] at hc; cases hc)
        (.inr (fun h => by rw [h] at hc; cases hc)))
    have h2 : Dir4.all.any (fun d => points w (x.step4 d) d.opposite &&
          decide (a.level (x.step4 d) > 0)) =
        Dir4.all.any (fun d => points w (x.step4 d) d.opposite &&
          decide (b.level (x.step4 d) > 0)) :=
      any_congr' (fun d _ => and_level_agree hab (fun hc => by
        simp only [points, Bool.and_eq_true] at hc
        exact hS.step hxS hxa (e := d.toDir6)
          (fun h => by have := hc.1; rw [step4_eq, h] at this; cases this)
          (.inr (fun h => by have := hc.1; rw [step4_eq, h] at this; cases this))))
    simp only [dustPowered, h1, h2]
  · have : (w x).isSolid = false := by
      cases h : w x <;> first | rfl | exact absurd h hw
    simp [dustPowered, this]

theorem blockPowered_agree (hS : Closed w S) (hab : AgreeOn S a b) {x : Pos}
    (hx : w x = .solid → S x) : blockPowered w a x = blockPowered w b x := by
  simp only [blockPowered, strongPowered_agree hS hab hx, dustPowered_agree hS hab hx]

theorem drivesDust_agree (hS : Closed w S) (hab : AgreeOn S a b) {c : Pos} (hc : S c)
    (hca : w c ≠ .air) (hcs : w c ≠ .solid) (e : Dir6) :
    drivesDust w a c e = drivesDust w b c e := by
  have hn : w (c.step e) ≠ .air → S (c.step e) := fun h => hS.step hc hca h (.inl hcs)
  unfold drivesDust
  simp only
  split
  next t heq => rw [(hab _ (hn (by rw [heq]; exact fun h => by cases h))).1]
  next t heq => rw [(hab _ (hn (by rw [heq]; exact fun h => by cases h))).1]
  next t heq => rw [(hab _ (hn (by rw [heq]; exact fun h => by cases h))).1]
  next heq => exact strongPowered_agree hS hab (fun h => hn (ne_air_of_solid h))
  next => rfl

/-- The dust a dust cell reads lies in the same closed set. -/
theorem dustNeighbors_closed (hS : Closed w S) {c n : Pos} (hc : S c) (hcd : w c = .dust)
    (hn : n ∈ dustNeighbors w c) : S n := by
  have hca : w c ≠ .air := by rw [hcd]; exact fun h => by cases h
  have hcs : w c ≠ .solid := by rw [hcd]; exact fun h => by cases h
  unfold dustNeighbors at hn
  obtain ⟨hmem, hnd⟩ := List.mem_filter.1 hn
  have hnd' : w n = .dust := by
    cases h : w n <;> rw [h] at hnd <;> first | rfl | cases hnd
  have hna : w n ≠ .air := by rw [hnd']; exact fun h => by cases h
  have hns : w n ≠ .solid := by rw [hnd']; exact fun h => by cases h
  simp only [List.mem_flatMap] at hmem
  obtain ⟨d, _, hq⟩ := hmem
  simp only [List.mem_cons] at hq
  rcases hq with rfl | hq
  · exact hS.step hc hca (e := d.toDir6) hna (.inl hcs)
  · split at hq
    · next hsol =>
      split at hq
      · simp at hq
      · simp only [List.mem_singleton] at hq
        subst hq
        have hmid : w (c.step4 d) ≠ .air := fun h => by rw [h] at hsol; cases hsol
        exact hS.step (hS.step hc hca (e := d.toDir6) hmid (.inl hcs)) hmid hna (.inr hns)
    · simp only [List.mem_singleton] at hq
      exact (hS.diag c n ⟨hcd, hnd', d, .inl hq⟩).1 hc

theorem dustTarget_agree (hS : Closed w S) (hab : AgreeOn S a b) {c : Pos} (hc : S c)
    (hcd : w c = .dust) : dustTarget w a c = dustTarget w b c := by
  have hca : w c ≠ .air := by rw [hcd]; exact fun h => by cases h
  have hcs : w c ≠ .solid := by rw [hcd]; exact fun h => by cases h
  have hd : Dir6.all.any (drivesDust w a c) = Dir6.all.any (drivesDust w b c) :=
    any_congr' (fun e _ => drivesDust_agree hS hab hc hca hcs e)
  have hf : (dustNeighbors w c).foldl (fun m n => max m (a.level n - 1)) 0 =
      (dustNeighbors w c).foldl (fun m n => max m (b.level n - 1)) 0 :=
    foldl_congr' 0 (fun m n hn => by rw [(hab n (dustNeighbors_closed hS hc hcd hn)).2])
  simp only [dustTarget, hd, hf]

theorem repeaterInput_agree (hS : Closed w S) (hab : AgreeOn S a b) {r : Pos} (hr : S r)
    (hra : w r ≠ .air) (hrs : w r ≠ .solid) (d : Dir4) :
    repeaterInput w a r d = repeaterInput w b r d := by
  have hn : w (r.step4 d) ≠ .air → S (r.step4 d) :=
    fun h => hS.step hr hra (e := d.toDir6) h (.inl hrs)
  unfold repeaterInput
  simp only
  split
  next heq => rw [(hab _ (hn (by rw [heq]; exact fun h => by cases h))).2]
  next t heq => rw [(hab _ (hn (by rw [heq]; exact fun h => by cases h))).1]
  next t heq => rw [(hab _ (hn (by rw [heq]; exact fun h => by cases h))).1]
  next t heq => rw [(hab _ (hn (by rw [heq]; exact fun h => by cases h))).1]
  next heq => exact blockPowered_agree hS hab (fun h => hn (ne_air_of_solid h))
  next => rfl

/-- **A cell of a closed set reads the state only inside the set.** -/
theorem cellSettled_agree (hS : Closed w S) (hab : AgreeOn S a b) {i j : Pos → Bool} {p : Pos}
    (hp : S p) (hi : i p = j p) : cellSettled w a i p = cellSettled w b j p := by
  unfold cellSettled
  split
  next t heq => rw [(hab p hp).1, hi]
  next t heq =>
    have hpa : w p ≠ .air := by rw [heq]; exact fun h => by cases h
    have hps : w p ≠ .solid := by rw [heq]; exact fun h => by cases h
    rw [(hab p hp).1,
      blockPowered_agree hS hab (fun h => hS.step hp hpa (ne_air_of_solid h) (.inl hps))]
  next d heq =>
    have hpa : w p ≠ .air := by rw [heq]; exact fun h => by cases h
    have hps : w p ≠ .solid := by rw [heq]; exact fun h => by cases h
    rw [(hab p hp).1, repeaterInput_agree hS hab hp hpa hps]
  next heq => rw [(hab p hp).2, dustTarget_agree hS hab hp heq]
  next => rfl

end Agree

/-! ## Gluing two settled states along a closed set -/

open Classical in
/-- `a` on `S`, `b` elsewhere. -/
noncomputable def glueState (S : Pos → Prop) (a b : State) : State :=
  ⟨fun q => if S q then a.lit q else b.lit q, fun q => if S q then a.level q else b.level q⟩

open Classical in
/-- `i` on `S`, `j` elsewhere. -/
noncomputable def glueInput (S : Pos → Prop) (i j : Pos → Bool) : Pos → Bool :=
  fun q => if S q then i q else j q

/-- **Gluing.** Two settled states glued along a closed set are settled for the glued input. -/
theorem settled_glue {w : World} {S : Pos → Prop} (hS : Closed w S) {a b : State}
    {i j : Pos → Bool} (ha : Settled w a i) (hb : Settled w b j) :
    Settled w (glueState S a b) (glueInput S i j) := by
  intro p
  by_cases hp : S p
  · rw [cellSettled_agree hS (b := a) (j := i) (fun q hq => by simp [glueState, hq]) hp
      (by simp [glueInput, hp])]
    exact ha p
  · rw [cellSettled_agree hS.not (b := b) (j := j) (fun q hq => by simp [glueState, hq]) hp
      (by simp [glueInput, hp])]
    exact hb p

/-- Lever inputs matter only at the levers (local copy of `Search.Core.settled_congr_input`). -/
theorem settled_input_congr {w : World} {st : State} {i1 i2 : Pos → Bool}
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

/-! ## Dependency ⇒ chain -/

section Dependency

variable {w : World} {cells : List Pos} {i j : Pos → Bool} {stage : Pos → Nat} {a b : State}
  {o : Pos}

/--
**Dependency stays inside a closed set.** In a finite staged world, if the output cell `o`
shows different values in settled states for the inputs `i` and `j`, every closed set that
contains `o` contains a lever at which `i` and `j` differ.
-/
theorem dependency_closed (hfin : FiniteWorld w cells) (hst : Staged w j stage)
    (ha : Settled w a i) (hb : Settled w b j) (ho : OutCell w o)
    (hne : obsAt w o a ≠ obsAt w o b) {S : Pos → Prop} (hS : Closed w S) (hoS : S o) :
    ∃ ℓ att, w ℓ = .switch att ∧ i ℓ ≠ j ℓ ∧ S ℓ := by
  apply Classical.byContradiction
  intro hno
  have hglue := settled_glue hS ha hb
  have hin : ∀ p att, w p = .switch att → glueInput S i j p = j p := by
    intro p att hp
    by_cases hpS : S p
    · simp only [glueInput, hpS, ite_true]
      apply Classical.byContradiction
      intro hd
      exact hno ⟨p, att, hp, hd, hpS⟩
    · simp [glueInput, hpS]
  obtain ⟨hga, hda⟩ := settled_unique hfin hst (settled_input_congr hin hglue) hb
  apply hne
  have h1 : obsAt w o a = obsAt w o (glueState S a b) := by
    simp [obsAt, glueState, hoS]
  rw [h1]
  unfold obsAt
  rcases ho with h | ⟨d, h⟩ | ⟨t, h⟩
  · rw [hda o (by rw [h]; rfl)]; simp [h, Block.isDust]
  · rw [hga o (by simp [isGate, h])]; simp [h, Block.isDust]
  · rw [hga o (by simp [isGate, h])]; simp [h, Block.isDust]

/-- **Dependency ⇒ chain, no placement hypothesis** (steps: a signal step, or a dust stair). -/
theorem dependency_wconn (hfin : FiniteWorld w cells) (hst : Staged w j stage)
    (ha : Settled w a i) (hb : Settled w b j) (ho : OutCell w o)
    (hne : obsAt w o a ≠ obsAt w o b) :
    ∃ ℓ att, w ℓ = .switch att ∧ i ℓ ≠ j ℓ ∧ WConn w ℓ o := by
  obtain ⟨ℓ, att, h1, h2, h3⟩ :=
    dependency_closed hfin hst ha hb ho hne (closed_wconn w o) .refl
  exact ⟨ℓ, att, h1, h2, h3.symm⟩

/--
**Dependency ⇒ signal chain.** With dust on non-air cells, a lever at which the inputs differ
is joined to the output cell by non-air cells, consecutive ones sharing a face and never two
solid blocks in a row.
-/
theorem dependency_sconn (hfin : FiniteWorld w cells) (hd : DustBased w)
    (hst : Staged w j stage) (ha : Settled w a i) (hb : Settled w b j) (ho : OutCell w o)
    (hne : obsAt w o a ≠ obsAt w o b) :
    ∃ ℓ att, w ℓ = .switch att ∧ i ℓ ≠ j ℓ ∧ SConn w ℓ o := by
  obtain ⟨ℓ, att, h1, h2, h3⟩ := dependency_wconn hfin hst ha hb ho hne
  exact ⟨ℓ, att, h1, h2, h3.sconn hd⟩

/-- **Dependency ⇒ face chain** (`dependency_sconn` without the solid-solid restriction). -/
theorem dependency_fconn (hfin : FiniteWorld w cells) (hd : DustBased w)
    (hst : Staged w j stage) (ha : Settled w a i) (hb : Settled w b j) (ho : OutCell w o)
    (hne : obsAt w o a ≠ obsAt w o b) :
    ∃ ℓ att, w ℓ = .switch att ∧ i ℓ ≠ j ℓ ∧ FConn w ℓ o := by
  obtain ⟨ℓ, att, h1, h2, h3⟩ := dependency_sconn hfin hd hst ha hb ho hne
  exact ⟨ℓ, att, h1, h2, h3.fconn⟩

/-- `f` depends on input bit `k`: two cases that differ in bit `k` only give different values. -/
def DependsOn (f : Nat → Bool) (k : Nat) : Prop :=
  ∃ x y, (∀ m, m ≠ k → x.testBit m = y.testBit m) ∧ f x ≠ f y

/-- Flipping bit `k` of one case changes `f`. -/
theorem dependsOn_of_flip {f : Nat → Bool} {k x : Nat} (h : f x ≠ f (x ^^^ 2 ^ k)) :
    DependsOn f k :=
  ⟨x, x ^^^ 2 ^ k, fun m hm => by
    have hkm : decide (k = m) = false := decide_eq_false (fun e => hm e.symm)
    rw [Nat.testBit_xor, Nat.testBit_two_pow, hkm, Bool.xor_false], h⟩

/--
**The lever of a bit the output depends on is chained to the output.** `ℓ` is the only lever
that reads bit `k` (every other lever reads another bit), `o` shows `f` in every settled
state, and `f` depends on bit `k`.
-/
theorem lever_sconn (hfin : FiniteWorld w cells) (hd : DustBased w) {i0 : Pos → Bool}
    (hst : Staged w i0 stage) {enc : Nat → Pos → Bool} {ℓ : Pos} {k : Nat} {f : Nat → Bool}
    (hbits : ∀ p att, w p = .switch att → p ≠ ℓ → ∃ m, m ≠ k ∧ ∀ x, enc x p = x.testBit m)
    (ho : OutCell w o) (himp : ImplementsAll w enc (obsAt w o) f) (hdep : DependsOn f k) :
    SConn w ℓ o := by
  obtain ⟨x, y, hxy, hne⟩ := hdep
  obtain ⟨⟨sa, hsa⟩, hfa⟩ := himp x
  obtain ⟨⟨sb, hsb⟩, hfb⟩ := himp y
  obtain ⟨ℓ', att, hsw, hdiff, hconn⟩ :=
    dependency_sconn hfin hd (staged_input hst) hsa hsb ho
      (by rw [hfa sa hsa, hfb sb hsb]; exact hne)
  by_cases hl : ℓ' = ℓ
  · rw [← hl]; exact hconn
  · obtain ⟨m, hm, hx⟩ := hbits ℓ' att hsw hl
    exact absurd (by rw [hx x, hx y, hxy m hm]) hdiff

/-- `lever_sconn` as a face chain. -/
theorem lever_fconn (hfin : FiniteWorld w cells) (hd : DustBased w) {i0 : Pos → Bool}
    (hst : Staged w i0 stage) {enc : Nat → Pos → Bool} {ℓ : Pos} {k : Nat} {f : Nat → Bool}
    (hbits : ∀ p att, w p = .switch att → p ≠ ℓ → ∃ m, m ≠ k ∧ ∀ x, enc x p = x.testBit m)
    (ho : OutCell w o) (himp : ImplementsAll w enc (obsAt w o) f) (hdep : DependsOn f k) :
    FConn w ℓ o :=
  (lever_sconn hfin hd hst hbits ho himp hdep).fconn

end Dependency

/-! ## Counting: polycubes and the half-perimeter bound -/

/-- A face-connected set of cells listed in an order in which each new cell touches an
earlier one (a polycube). No world. -/
inductive Poly : List Pos → Prop
  | single (p : Pos) : Poly [p]
  | cons {D : List Pos} {c d : Pos} (e : Dir6) :
      Poly D → d ∈ D → c = d.step e → c ∉ D → Poly (c :: D)

/-- A polycube of non-air cells of `w`. -/
inductive Grown (w : World) : List Pos → Prop
  | single {p : Pos} : w p ≠ .air → Grown w [p]
  | cons {D : List Pos} {c d : Pos} : Grown w D → d ∈ D → Link w d c → c ∉ D → Grown w (c :: D)

theorem Grown.poly {w : World} {D : List Pos} (h : Grown w D) : Poly D := by
  induction h with
  | single _ => exact .single _
  | cons _ hd l hc ih =>
    obtain ⟨_, _, e, he⟩ := l
    exact .cons e ih hd he hc

theorem Grown.nodup {w : World} {D : List Pos} (h : Grown w D) : D.Nodup := by
  induction h with
  | single _ => simp
  | cons _ _ _ hc ih => exact List.nodup_cons.2 ⟨hc, ih⟩

theorem Grown.ne_air {w : World} {D : List Pos} (h : Grown w D) : ∀ p ∈ D, w p ≠ .air := by
  induction h with
  | single hp => intro q hq; rw [List.mem_singleton.1 hq]; exact hp
  | cons _ _ l _ ih =>
    intro q hq
    rcases List.mem_cons.1 hq with rfl | hq
    · exact l.2.1
    · exact ih q hq

/-- A grown set extends along a chain. -/
theorem Grown.extend {w : World} {D : List Pos} (hD : Grown w D) {p q : Pos} (hp : p ∈ D)
    (h : FConn w p q) : ∃ D', Grown w D' ∧ (∀ x ∈ D, x ∈ D') ∧ q ∈ D' := by
  induction h with
  | refl => exact ⟨D, hD, fun _ hx => hx, hp⟩
  | @step q r _ l ih =>
    obtain ⟨D', hD', hsub, hq⟩ := ih
    by_cases hr : r ∈ D'
    · exact ⟨D', hD', hsub, hr⟩
    · exact ⟨r :: D', .cons hD' hq l hr, fun x hx => List.mem_cons_of_mem _ (hsub x hx),
        List.mem_cons_self⟩

/-- **A grown set through all terminals of one chain component.** -/
theorem Grown.cover {w : World} {t0 : Pos} (h0 : w t0 ≠ .air) (T : List Pos)
    (hT : ∀ t ∈ T, FConn w t0 t) : ∃ D, Grown w D ∧ t0 ∈ D ∧ ∀ t ∈ T, t ∈ D := by
  induction T with
  | nil => exact ⟨[t0], .single h0, List.mem_singleton.2 rfl, fun _ h => by cases h⟩
  | cons t T ih =>
    obtain ⟨D, hD, h0D, hTD⟩ := ih (fun u hu => hT u (List.mem_cons_of_mem _ hu))
    obtain ⟨D', hD', hsub, htD⟩ := hD.extend h0D (hT t List.mem_cons_self)
    refine ⟨D', hD', hsub _ h0D, fun u hu => ?_⟩
    rcases List.mem_cons.1 hu with rfl | hu
    · exact htD
    · exact hsub _ (hTD u hu)

/-- **A polycube of `m` cells lies in a box whose three sides sum to at most `m - 1`.** -/
theorem Poly.box {D : List Pos} (h : Poly D) : ∃ lo hi : Pos,
    (∀ p ∈ D, lo.x ≤ p.x ∧ p.x ≤ hi.x ∧ lo.y ≤ p.y ∧ p.y ≤ hi.y ∧ lo.z ≤ p.z ∧ p.z ≤ hi.z) ∧
    (hi.x - lo.x) + (hi.y - lo.y) + (hi.z - lo.z) + 1 ≤ (D.length : Int) := by
  induction h with
  | single p => exact ⟨p, p, fun q hq => by rw [List.mem_singleton.1 hq]; omega, by simp⟩
  | @cons D c d e _ hd he _ ih =>
    obtain ⟨lo, hi, hbox, hlen⟩ := ih
    have hdb := hbox d hd
    refine ⟨⟨min lo.x c.x, min lo.y c.y, min lo.z c.z⟩,
      ⟨max hi.x c.x, max hi.y c.y, max hi.z c.z⟩, fun p hp => ?_, ?_⟩
    · rcases List.mem_cons.1 hp with rfl | hp
      · simp only; omega
      · have := hbox p hp
        simp only; omega
    · have hcx : c.x = (d.step e).x := by rw [he]
      have hcy : c.y = (d.step e).y := by rw [he]
      have hcz : c.z = (d.step e).z := by rw [he]
      simp only [List.length_cons, Int.natCast_add, Int.natCast_one]
      cases e <;> simp only [Pos.step] at hcx hcy hcz <;> omega

/-- The extents of any terminals of a polycube, plus one, are at most its size. -/
theorem Poly.span {D : List Pos} (h : Poly D) {p1 p2 p3 p4 p5 p6 : Pos} (h1 : p1 ∈ D)
    (h2 : p2 ∈ D) (h3 : p3 ∈ D) (h4 : p4 ∈ D) (h5 : p5 ∈ D) (h6 : p6 ∈ D) :
    (p1.x - p2.x).natAbs + (p3.y - p4.y).natAbs + (p5.z - p6.z).natAbs + 1 ≤ D.length := by
  obtain ⟨lo, hi, hbox, hlen⟩ := h.box
  have := hbox p1 h1; have := hbox p2 h2; have := hbox p3 h3
  have := hbox p4 h4; have := hbox p5 h5; have := hbox p6 h6
  omega

section Count

variable {w : World} {cells : List Pos}

/--
**Steiner form.** The blocks of a finite world contain a polycube through every terminal
chained to `t0`; any lower bound on the size of such a polycube bounds the blocks.
-/
theorem steiner_bound (hfin : FiniteWorld w cells) {t0 : Pos} (h0 : w t0 ≠ .air) {T : List Pos}
    (hT : ∀ t ∈ T, FConn w t0 t) :
    ∃ D, Poly D ∧ D.Nodup ∧ t0 ∈ D ∧ (∀ t ∈ T, t ∈ D) ∧ D.length ≤ blocks w cells := by
  obtain ⟨D, hD, h0D, hTD⟩ := Grown.cover h0 T hT
  exact ⟨D, hD.poly, hD.nodup, h0D, hTD, length_le_blocks hfin hD.nodup hD.ne_air⟩

/--
**Half-perimeter wiring bound.** For terminals in one chain component, the x, y and z extents
of any of them, plus one, are at most the number of blocks.
-/
theorem fconn_span (hfin : FiniteWorld w cells) {t0 : Pos} (h0 : w t0 ≠ .air) {T : List Pos}
    (hT : ∀ t ∈ T, FConn w t0 t) {p1 p2 p3 p4 p5 p6 : Pos} (h1 : p1 ∈ t0 :: T)
    (h2 : p2 ∈ t0 :: T) (h3 : p3 ∈ t0 :: T) (h4 : p4 ∈ t0 :: T) (h5 : p5 ∈ t0 :: T)
    (h6 : p6 ∈ t0 :: T) :
    (p1.x - p2.x).natAbs + (p3.y - p4.y).natAbs + (p5.z - p6.z).natAbs + 1 ≤ blocks w cells := by
  obtain ⟨D, hD, -, h0D, hTD, hlen⟩ := steiner_bound hfin h0 hT
  have hmem : ∀ p, p ∈ t0 :: T → p ∈ D := fun p hp => by
    rcases List.mem_cons.1 hp with rfl | hp
    · exact h0D
    · exact hTD p hp
  exact Nat.le_trans (hD.span (hmem _ h1) (hmem _ h2) (hmem _ h3) (hmem _ h4) (hmem _ h5)
    (hmem _ h6)) hlen

/-- **Two chained cells: `blocks ≥ dist1 + 1`.** -/
theorem fconn_dist (hfin : FiniteWorld w cells) {p q : Pos} (hp : w p ≠ .air)
    (h : FConn w p q) : dist1 p q + 1 ≤ blocks w cells := by
  have hT : ∀ t ∈ [q], FConn w p t := fun t ht => by rw [List.mem_singleton.1 ht]; exact h
  have hpm : p ∈ p :: [q] := List.mem_cons_self
  have hqm : q ∈ p :: [q] := List.mem_cons_of_mem _ (List.mem_singleton.2 rfl)
  exact fconn_span hfin hp hT hpm hqm hpm hqm hpm hqm

/--
**Wiring bound for one lever and one output.** If the output at `o` depends on the bit of
lever `ℓ`, the world has at least `dist1 ℓ o + 1` blocks.
-/
theorem lever_dist_bound (hfin : FiniteWorld w cells) (hd : DustBased w) {i0 : Pos → Bool}
    {stage : Pos → Nat} (hst : Staged w i0 stage) {enc : Nat → Pos → Bool} {ℓ o : Pos} {k : Nat}
    {f : Nat → Bool} {att : Attach} (hl : w ℓ = .switch att)
    (hbits : ∀ p att, w p = .switch att → p ≠ ℓ → ∃ m, m ≠ k ∧ ∀ x, enc x p = x.testBit m)
    (ho : OutCell w o) (himp : ImplementsAll w enc (obsAt w o) f) (hdep : DependsOn f k) :
    dist1 ℓ o + 1 ≤ blocks w cells :=
  fconn_dist hfin (by rw [hl]; exact fun h => by cases h)
    (lever_fconn hfin hd hst hbits ho himp hdep)

end Count

end RedstoneFormal.Domain.Wire
