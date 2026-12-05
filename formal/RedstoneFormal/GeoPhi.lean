import RedstoneFormal.Phi
import RedstoneFormal.Physics

/-!
# Geometric Φ: the rsdsl power relations over a block world

`Phi.lean` keeps `Feeds` abstract. This file transcribes the geometry that
decides which `Feeds(src, dst, from, to)` exist for a block assignment, from
`exact_placer.rsdsl`:

* rules "전원 관계: …" (six rules, one per source kind),
* `def Stick`, `def Conn`, `def Points` (the physical `conn`/`points` of
  `Physics.lean` are the same formulas over the decoded world),
* `def Strong`, `def Hard`,
* rules "가루·리피터·바닥 토치는 아래 칸이 블록이어야 함" and
  "벽 토치·스위치는 붙은 쪽 칸이 블록이어야 함" (`Support`).

The rsdsl `Kind[c]` has the same members as `Physics.Block` except that
`Switch(a, k)` also names its input class `k`; `decodeKind` forgets `k`, and
the class only decides the lever input (`inputOf`). The grounder's
`where not known_air(c)` guards are omitted: a known-air cell has `Kind = Air`,
so every relation they skip is false anyway.

`toElectrical` is the projection to the abstract `Electrical` of `Phi.lean`:
its `feeds` is this geometry, `powered` is `Powered[k, c]`, `strong` is
`Strong[k, c]`, and there are no state cuts (combinational instances).
-/

namespace RedstoneFormal.Geo

open Physics

/-! ## Positions -/

theorem pos_eq_iff {p q : Pos} : p = q ↔ p.x = q.x ∧ p.y = q.y ∧ p.z = q.z := by
  cases p; cases q; simp

theorem step_opposite (p : Pos) (d : Dir6) : (p.step d).step d.opposite = p := by
  rw [pos_eq_iff]; cases d <;> simp [Pos.step, Dir6.opposite]

theorem step_inj {p : Pos} {d e : Dir6} (h : p.step d = p.step e) : d = e := by
  rw [pos_eq_iff] at h
  cases d <;> cases e <;> simp [Pos.step] at h <;> first | rfl | omega

theorem step_ne_self (p : Pos) (d : Dir6) : p.step d ≠ p := by
  intro h; rw [pos_eq_iff] at h; cases d <;> simp [Pos.step] at h <;> omega

theorem eq_step_iff {p q : Pos} {d : Dir6} : q = p.step d ↔ p = q.step d.opposite := by
  constructor
  · rintro rfl; exact (step_opposite p d).symm
  · rintro rfl
    have := step_opposite q d.opposite
    cases d <;> simp_all [Dir6.opposite]

theorem toDir6_opposite (d : Dir4) : d.opposite.toDir6 = d.toDir6.opposite := by
  cases d <;> rfl

theorem toDir6_inj {d e : Dir4} (h : d.toDir6 = e.toDir6) : d = e := by
  cases d <;> cases e <;> simp_all [Dir4.toDir6]

theorem Dir6.opposite_opposite (d : Dir6) : d.opposite.opposite = d := by cases d <;> rfl

theorem Dir4.opposite_opposite (d : Dir4) : d.opposite.opposite = d := by cases d <;> rfl

theorem mem_Dir4_all (d : Dir4) : d ∈ Dir4.all := by cases d <;> simp [Dir4.all]

theorem mem_Dir6_all (d : Dir6) : d ∈ Dir6.all := by cases d <;> simp [Dir6.all]

theorem mem_Attach_all (a : Attach) : a ∈ Attach.all := by
  cases a with
  | floor => simp [Attach.all]
  | wall d => cases d <;> simp [Attach.all, Dir4.all]

theorem step4_eq (p : Pos) (d : Dir4) : p.step4 d = p.step d.toDir6 := rfl

/-! ## Kinds and decoding -/

/-- rsdsl `choice Kind[c]`; `Switch(a, k)` carries its input class `k`. -/
inductive Kind (Class : Type) where
  | air
  | solid
  | dust
  | torch (a : Attach)
  | repeater (d : Dir4)
  | switch (a : Attach) (k : Class)

/-- The block a kind places: a switch's class is not part of the world. -/
def decodeKind {Class : Type} : Kind Class → Block
  | .air => .air
  | .solid => .solid
  | .dust => .dust
  | .torch a => .torch a
  | .repeater d => .repeater d
  | .switch a _ => .switch a

/-- `decode κ`: the block world of a Kind assignment. -/
def decode {Class : Type} (κ : Pos → Kind Class) : World := fun p => decodeKind (κ p)

/-- `in(q)`: a lever at `p` is on in case `q` exactly when its class is (`on(k, q)`). -/
def inputOf {Class Case : Type} (κ : Pos → Kind Class) (on : Class → Case → Bool) (q : Case)
    (p : Pos) : Bool :=
  match κ p with
  | .switch _ k => on k q
  | _ => false

/-! ## rsdsl `Hard`, `Strong` and `Feeds` -/

section Geometry

variable (w : World)

/-- rsdsl `def Hard[c]`: a block with a strong driver next to it (on or off). -/
def hard (c : Pos) : Bool :=
  (w c).isSolid && ((w (c.step .down)).isTorch ||
    Dir4.all.any (fun d => w (c.step4 d) == .repeater d) ||
    Attach.all.any (fun a => w (c.step a.dir.opposite) == .switch a))

/-- rsdsl `def Strong[k, c]` with `Powered[k, ·] = pw`. -/
def strong (pw : Pos → Bool) (c : Pos) : Bool :=
  (w c).isSolid && (((w (c.step .down)).isTorch && pw (c.step .down)) ||
    Dir4.all.any (fun d => w (c.step4 d) == .repeater d && pw (c.step4 d)) ||
    Attach.all.any (fun a =>
      w (c.step a.dir.opposite) == .switch a && pw (c.step a.dir.opposite)))

/--
`Feeds(s, t, from, to)`: the disjunction of the `|=` clauses of the six rules
"전원 관계: …". `points` is rsdsl `Points` (same formula, see `Physics.lean`).
-/
def feeds (s t : Pos) : Source → Sink → Bool
  -- "가루 ↔ 옆 가루 / 계단 가루"
  | .dust, .dust => (w s).isDust && (w t).isDust &&
      Dir4.all.any (fun d =>
        t == s.step4 d ||
        (t == (s.step4 d).step .up && !(w (s.step .up)).isSolid) ||
        (s == (t.step4 d).step .up && !(w (t.step .up)).isSolid))
  -- "가루 → 받침·가리키는 블록(약전원), 뒤에서 읽는 리피터"
  | .dust, .solid => (w s).isDust &&
      (t == s.step .down || Dir4.all.any (fun d => t == s.step4 d && points w s d && (w t).isSolid))
  | .dust, .repeater => (w s).isDust &&
      Dir4.all.any (fun d => t == s.step4 d && w t == .repeater d.opposite)
  -- "토치 → 주변 가루·리피터, 위 블록(강전원)"
  | .torch, .solid => (w s).isTorch && t == s.step .up && (w t).isSolid
  | .torch, .dust => (w s).isTorch && (w t).isDust &&
      Dir6.all.any (fun d => d != .up && t == s.step d)
  | .torch, .repeater => (w s).isTorch &&
      Dir4.all.any (fun d => t == s.step4 d && w t == .repeater d.opposite)
  -- "리피터 → 앞쪽 블록/가루/같은 방향 리피터"
  | .repeater, j =>
      match w s with
      | .repeater d => t == s.step4 d.opposite &&
          (match j with
           | .solid => (w t).isSolid
           | .dust => (w t).isDust
           | .repeater => w t == .repeater d)
      | _ => false
  -- "블록 → 읽는 리피터; 강전원 블록 → 주변 가루"
  | .solid, .repeater => (w s).isSolid &&
      Dir4.all.any (fun d => t == s.step4 d && w t == .repeater d.opposite)
  | .solid, .dust => hard w s && (w t).isDust && Dir6.all.any (fun d => t == s.step d)
  | .solid, .solid => false
  -- "스위치 → 붙은 블록(강전원), 주변 가루·리피터"
  | .switch, j =>
      match w s with
      | .switch a =>
        match j with
        | .solid => t == s.step a.dir
        | .dust => (w t).isDust && Dir6.all.any (fun d => d != a.dir && t == s.step d)
        | .repeater => Dir4.all.any (fun d =>
            d.toDir6 != a.dir && t == s.step4 d && w t == .repeater d.opposite)
      | _ => false

end Geometry

/--
Rules "가루·리피터·바닥 토치는 아래 칸이 블록이어야 함" and
"벽 토치·스위치는 붙은 쪽 칸이 블록이어야 함" (`Support`, part of `Adm`).
-/
structure Support (w : World) : Prop where
  dust : ∀ c, w c = .dust → (w (c.step .down)).isSolid = true
  repeater : ∀ c d, w c = .repeater d → (w (c.step .down)).isSolid = true
  torch : ∀ c a, w c = .torch a → (w (c.step a.dir)).isSolid = true
  switch : ∀ c a, w c = .switch a → (w (c.step a.dir)).isSolid = true

/-! ## Projection to the abstract electrical fragment -/

/-- The abstract `Electrical` of `Phi.lean` that a geometric solution projects to. -/
def toElectrical {Case : Type} (w : World) (pw : Case → Pos → Bool) : Electrical Pos Case where
  feeds e := feeds w e.src e.dst e.source e.sink = true
  powered q c := pw q c = true
  strong q c := strong w (pw q) c = true
  cut _ _ := False

/-- Torches of a world and their supports `step(t, dir(a))`. -/
def torchesOf (w : World) : Torches Pos where
  torch t := (w t).isTorch = true
  support t := match w t with
    | .torch a => t.step a.dir
    | _ => t

end RedstoneFormal.Geo
