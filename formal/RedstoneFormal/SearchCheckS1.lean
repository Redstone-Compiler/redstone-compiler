import RedstoneFormal.SearchCore

/-!
# Track S1: the proof-tree checker on cell lists, with whole-box propagation

The S0 checker (`SearchCheck.lean`) keeps the partial assignment as a function
`Dom` built from chains of `Dom.restrict`, so every cell lookup costs the depth of
the tree. `checkS1` keeps it as the list of the box's cell masks (the
representation of `crates/exact-core`), and adds the node

* `fix t` — run `Core.propagate` (support and attachment propagation over the whole
  box to a fixpoint, the Lean twin of Rust `exact_core::propagate`) and continue
  with `t`; accepted outright when propagation reports `dead`;
* `dead` — a leaf: that propagation reports `dead`.

Splits, registered propagators (`props`) and every S0 leaf work as in `checkAt`,
on `toDom` of the list.

**Theorem (`checkS1_sound`).** `checkS1 I b t = true → NoLayoutWithin I b`.
-/

namespace RedstoneFormal.Search.Core

open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search

/-- The list's partial assignment as a `Dom` (air outside the box). -/
def toDom (bx : Box) (a : List Nat) : Dom :=
  fun p => if bx.contains p then a[cellIdx bx p]! else airMask

/-- The root list: every kind in every cell. -/
def baseList (bx : Box) : List Nat := List.replicate bx.size allKinds

/-- Narrow cell `k` to `m`. -/
def narrow (a : List Nat) (k m : Nat) : List Nat := a.set k (a[k]! &&& m)

/-- The checker on cell lists. -/
def checkL (reg : List Propagator) (I : Instance) (b : Nat) : List Nat → Tree → Bool
  | a, .fix t =>
    let r := propagate I.box.sx I.box.sy I.box.sz a (fixFuel a.length)
    r.1 || checkL reg I b r.2 t
  | a, .dead => (propagate I.box.sx I.box.sy I.box.sz a (fixFuel a.length)).1
  | a, .split p m yes no =>
    I.box.contains p &&
      (checkL reg I b (narrow a (cellIdx I.box p) m) yes &&
        checkL reg I b (narrow a (cellIdx I.box p) (allKinds ^^^ m)) no)
  | a, .prop r p t =>
    match reg[r]? with
    | none => false
    | some P =>
      match P.run I (toDom I.box a) p with
      | none => false
      | some (q, m) =>
        if I.box.contains q then checkL reg I b (narrow a (cellIdx I.box q) m) t
        else !m.testBit (kindIdx .air) || checkL reg I b a t
  | a, t => leafOk I b (toDom I.box a) t

/-- **The S1 checker**: `checkL` from `baseList`, with the registered propagators `props`. -/
def checkS1 (I : Instance) (b : Nat) (t : Tree) : Bool := checkL props I b (baseList I.box) t

section Sound

variable {I : Instance} {w : World}

theorem ext_toDom (hreal : Realizes I w) {a : List Nat} (hext : ExtA I.box a w)
    (hlen : a.length = I.box.size) : Ext (toDom I.box a) w := by
  intro p
  unfold toDom
  split
  · rename_i hc
    obtain ⟨hp, hlt⟩ := posOf_cellIdx hc
    have := hext (cellIdx I.box p) (by omega)
    rwa [hp] at this
  · rename_i hc
    rw [hreal.1 p (by simpa using hc)]; decide

theorem extA_base : ExtA I.box (baseList I.box) w := by
  intro i hi
  simp only [baseList, List.length_replicate] at hi
  simp only [baseList, List.getElem!_eq_getElem?_getD, List.getElem?_replicate, hi, ite_true,
    Option.getD_some]
  exact allKinds_testBit _

theorem ExtA.narrow {a : List Nat} (hext : ExtA I.box a w) (hlen : a.length = I.box.size)
    {p : Pos} (hp : I.box.contains p = true) {m : Nat} (hm : m.testBit (kindIdx (w p)) = true) :
    ExtA I.box (Core.narrow a (cellIdx I.box p) m) w ∧
      (Core.narrow a (cellIdx I.box p) m).length = I.box.size := by
  obtain ⟨hpos, hlt⟩ := posOf_cellIdx hp
  refine ⟨hext.set ?_, by simp [Core.narrow, hlen]⟩
  rw [hpos]
  have := hext (cellIdx I.box p) (by omega)
  rw [hpos] at this
  exact testBit_and_of this hm

theorem checkL_sound {reg : List Propagator} {b : Nat} (hreal : Realizes I w)
    (hb : blocks w I.box.cells ≤ b) :
    ∀ (t : Tree) (a : List Nat), checkL reg I b a t = true → ExtA I.box a w →
      a.length = I.box.size → False := by
  intro t
  induction t with
  | fix t ih =>
    intro a h hext hlen
    obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen (fixFuel a.length)
    simp only [checkL, hd, Bool.false_or] at h
    exact ih _ h he hl
  | dead =>
    intro a h hext hlen
    obtain ⟨hd, -, -⟩ := propagate_sound hreal hext hlen (fixFuel a.length)
    simp only [checkL, hd] at h
    cases h
  | split p m yes no ihy ihn =>
    intro a h hext hlen
    simp only [checkL, Bool.and_eq_true] at h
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
  | prop r p t ih =>
    intro a h hext hlen
    simp only [checkL] at h
    cases hP : reg[r]? with
    | none => rw [hP] at h; cases h
    | some P =>
      rw [hP] at h
      simp only at h
      cases hrun : P.run I (toDom I.box a) p with
      | none => rw [hrun] at h; cases h
      | some qm =>
        obtain ⟨q, m⟩ := qm
        rw [hrun] at h
        simp only at h
        have hm := P.sound I _ p q m w hrun (ext_toDom hreal hext hlen) hreal
        split at h
        · rename_i hq
          obtain ⟨he, hl⟩ := hext.narrow hlen hq hm
          exact ih _ h he hl
        · rename_i hq
          rw [hreal.1 q (by simpa using hq)] at hm
          simp only [hm, Bool.not_true, Bool.false_or] at h
          exact ih _ h hext hlen
  | bound fuel =>
    intro a h hext hlen
    exact checkAt_sound (reg := reg) hreal hb (.bound fuel) _ h (ext_toDom hreal hext hlen)
  | budget =>
    intro a h hext hlen
    exact checkAt_sound (reg := reg) hreal hb .budget _ h (ext_toDom hreal hext hlen)
  | levers =>
    intro a h hext hlen
    exact checkAt_sound (reg := reg) hreal hb .levers _ h (ext_toDom hreal hext hlen)
  | noOut =>
    intro a h hext hlen
    exact checkAt_sound (reg := reg) hreal hb .noOut _ h (ext_toDom hreal hext hlen)
  | noTorch k x y =>
    intro a h hext hlen
    exact checkAt_sound (reg := reg) hreal hb (.noTorch k x y) _ h (ext_toDom hreal hext hlen)
  | empty p =>
    intro a h hext hlen
    exact checkAt_sound (reg := reg) hreal hb (.empty p) _ h (ext_toDom hreal hext hlen)

end Sound

/--
**Soundness of the S1 checker.** A tree accepted by `checkS1` for instance `I` and
budget `b` shows that no layout realizing `I` has at most `b` blocks.
-/
theorem checkS1_sound {I : Instance} {b : Nat} {t : Tree} (h : checkS1 I b t = true) :
    NoLayoutWithin I b := by
  rintro ⟨w, hreal, hb⟩
  exact checkL_sound hreal hb t _ h extA_base (by simp [baseList])

/-! ## Examples (kernel evaluation) -/

/-- A one-cell box: propagation alone kills every non-air, non-solid kind, and the
remaining cell has no switch for the lever. -/
theorem inverter111_s1 : checkS1 inverter111 5 (.fix .levers) = true := by decide +kernel

/-- Dust alone in a one-cell box has nothing to stand on. -/
theorem dust111_dead :
    checkS1 inverter111 5 (.split ⟨0, 0, 0⟩ 4 .dead (.fix .levers)) = true := by decide +kernel

end RedstoneFormal.Search.Core
