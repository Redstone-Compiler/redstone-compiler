import RedstoneFormal.Domain.Dominance

/-!
# Domain theory: north–south (y) and 180° (xy) mirror invariance of S0

`Mirror` in `Domain/Dominance.lean` proves that S0 (the settled-state physics of
`Physics.lean`) is invariant under the east–west mirror `x ↦ -x`. The Exact placer's
mirror lex-leader rule (`box_symmetry`, `dsl::mirror_tuples`) also uses the mirror
`y ↦ -y` and the composite `(x, y) ↦ (-x, -y)`. This file closes both:

* `MirrorY.settled_mirror_iff`: the north–south mirror image of a world (every torch,
  lever and repeater with north and south swapped) has exactly the mirrored settled
  states; `MirrorY.implementsAll_mirror` carries an implemented function across.
  The proof follows `Mirror` relation by relation; `dustNeighbors` changes order and
  is handled as a permutation (`MirrorY.dustNeighbors_mirror`, `Mirror.foldl_max_perm`).
* `MirrorXY.settled_mirror_iff`, `MirrorXY.implementsAll_mirror`: the 180° turn
  `(x, y) ↦ (-x, -y)`, every direction replaced by its opposite (`Dir4.opposite`),
  as the composite of the two mirrors (`MirrorXY.mw_eq`).

S0 has no update order, so nothing here speaks about the Rust simulator's
transition check (`docs/exact_dominance.md` 4.3); see `docs/mirror_yxy.md`.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

namespace MirrorY

/-- North and south swapped. -/
def f4 : Dir4 → Dir4
  | .south => .north
  | .north => .south
  | d => d

def f6 : Dir6 → Dir6
  | .south => .north
  | .north => .south
  | e => e

def fA : Attach → Attach
  | .floor => .floor
  | .wall d => .wall (f4 d)

def fB : Block → Block
  | .torch a => .torch (fA a)
  | .repeater d => .repeater (f4 d)
  | .switch a => .switch (fA a)
  | b => b

/-- The mirror `y ↦ -y`. -/
def refl (p : Pos) : Pos := ⟨p.x, -p.y, p.z⟩

/-- The mirrored world. -/
def mw (w : World) : World := fun p => fB (w (refl p))

theorem refl_refl (p : Pos) : refl (refl p) = p := by
  cases p; simp [refl]

theorem refl_step (p : Pos) (e : Dir6) : refl (p.step e) = (refl p).step (f6 e) := by
  cases p; cases e <;> simp [refl, Pos.step, f6] <;> omega

theorem f4_toDir6 (d : Dir4) : (f4 d).toDir6 = f6 d.toDir6 := by cases d <;> rfl

theorem refl_step4 (p : Pos) (d : Dir4) : refl (p.step4 d) = (refl p).step4 (f4 d) := by
  simp only [Pos.step4, refl_step, f4_toDir6]

theorem f4_f4 (d : Dir4) : f4 (f4 d) = d := by cases d <;> rfl
theorem f6_f6 (e : Dir6) : f6 (f6 e) = e := by cases e <;> rfl
theorem fA_fA (a : Attach) : fA (fA a) = a := by
  cases a with
  | floor => rfl
  | wall d => cases d <;> rfl
theorem f4_opposite (d : Dir4) : f4 d.opposite = (f4 d).opposite := by cases d <;> rfl
theorem f6_opposite (e : Dir6) : f6 e.opposite = (f6 e).opposite := by cases e <;> rfl
theorem fA_dir (a : Attach) : (fA a).dir = f6 a.dir := by
  cases a with
  | floor => rfl
  | wall d => cases d <;> rfl

theorem isDust_fB (b : Block) : (fB b).isDust = b.isDust := by cases b <;> rfl
theorem isSolid_fB (b : Block) : (fB b).isSolid = b.isSolid := by cases b <;> rfl
theorem isTorch_fB (b : Block) : (fB b).isTorch = b.isTorch := by cases b <;> rfl
theorem sticks_fB (b : Block) : (fB b).sticks = b.sticks := by cases b <;> rfl
theorem repeaterOnAxis_fB (d : Dir4) (b : Block) :
    (fB b).repeaterOnAxis d = b.repeaterOnAxis (f4 d) := by
  rcases b with _|_|_|(_|e)|e|(_|e) <;> (try cases e) <;> cases d <;> decide
theorem fB_beq_repeater (b : Block) (d : Dir4) :
    (fB b == .repeater d) = (b == .repeater (f4 d)) := by
  rcases b with _|_|_|(_|e)|e|(_|e) <;> (try cases e) <;> cases d <;> decide
theorem fB_beq_switch (b : Block) (a : Attach) :
    (fB b == .switch a) = (b == .switch (fA a)) := by
  rcases b with _|_|_|(_|e)|e|(_|e) <;> rcases a with _|d <;> (try cases e) <;> (try cases d) <;>
    decide

theorem any4 (g : Dir4 → Bool) : Dir4.all.any (fun d => g (f4 d)) = Dir4.all.any g := by
  simp only [Dir4.all, List.any_cons, List.any_nil, f4, Bool.or_false]
  cases g .south <;> cases g .north <;> simp

theorem any6 (g : Dir6 → Bool) : Dir6.all.any (fun e => g (f6 e)) = Dir6.all.any g := by
  simp only [Dir6.all, List.any_cons, List.any_nil, f6, Bool.or_false]
  cases g .south <;> cases g .north <;> simp

theorem anyA (g : Attach → Bool) : Attach.all.any (fun a => g (fA a)) = Attach.all.any g := by
  simp only [Attach.all, Dir4.all, List.map_cons, List.map_nil, List.any_cons, List.any_nil, fA, f4,
    Bool.or_false]
  cases g (.wall .south) <;> cases g (.wall .north) <;> simp

section Physics

variable (w : World) (st : State)

theorem mw_apply (p : Pos) : mw w p = fB (w (refl p)) := rfl

theorem f6_up : f6 .up = .up := rfl
theorem f6_down : f6 .down = .down := rfl

theorem conn_mirror (c : Pos) (d : Dir4) : conn (mw w) c d = conn w (refl c) (f4 d) := by
  simp only [conn, mw_apply, refl_step4, refl_step, f6_up, f6_down, isDust_fB, sticks_fB,
    repeaterOnAxis_fB, isSolid_fB]

theorem points_mirror (c : Pos) (d : Dir4) : points (mw w) c d = points w (refl c) (f4 d) := by
  simp only [points, conn_mirror, mw_apply, isDust_fB]
  cases d <;> simp [Dir4.perp, f4, Bool.and_comm]

theorem strongPowered_mirror (b : Pos) :
    strongPowered (mw w) (stComp st refl) b = strongPowered w st (refl b) := by
  have h1 : Dir4.all.any (fun d => mw w (b.step4 d) == .repeater d && (stComp st refl).lit (b.step4 d)) =
      Dir4.all.any (fun d => w ((refl b).step4 d) == .repeater d && st.lit ((refl b).step4 d)) := by
    rw [← any4]
    refine any_congr' (fun d _ => ?_)
    rw [mw_apply, stComp_lit, refl_step4, fB_beq_repeater, f4_f4]
  have h2 : Attach.all.any (fun a => mw w (b.step a.dir.opposite) == .switch a &&
        (stComp st refl).lit (b.step a.dir.opposite)) =
      Attach.all.any (fun a => w ((refl b).step a.dir.opposite) == .switch a &&
        st.lit ((refl b).step a.dir.opposite)) := by
    rw [← anyA]
    refine any_congr' (fun a _ => ?_)
    rw [mw_apply, stComp_lit, refl_step, fB_beq_switch, fA_dir, f6_opposite, f6_f6, fA_fA]
  simp only [strongPowered]
  rw [h1, h2]
  simp only [mw_apply, stComp_lit, refl_step, f6_down, isSolid_fB, isTorch_fB]

theorem dustPowered_mirror (b : Pos) :
    dustPowered (mw w) (stComp st refl) b = dustPowered w st (refl b) := by
  have h3 : Dir4.all.any (fun d => points (mw w) (b.step4 d) d.opposite &&
        decide ((stComp st refl).level (b.step4 d) > 0)) =
      Dir4.all.any (fun d => points w ((refl b).step4 d) d.opposite &&
        decide (st.level ((refl b).step4 d) > 0)) := by
    rw [← any4]
    refine any_congr' (fun d _ => ?_)
    rw [points_mirror, stComp_level, refl_step4, f4_opposite, f4_f4]
  simp only [dustPowered]
  rw [h3]
  simp only [mw_apply, stComp_level, refl_step, f6_up, isSolid_fB, isDust_fB]

theorem blockPowered_mirror (b : Pos) :
    blockPowered (mw w) (stComp st refl) b = blockPowered w st (refl b) := by
  simp only [blockPowered, strongPowered_mirror, dustPowered_mirror]

theorem drivesDust_mirror (c : Pos) (e : Dir6) :
    drivesDust (mw w) (stComp st refl) c e = drivesDust w st (refl c) (f6 e) := by
  unfold drivesDust
  simp only [mw_apply, stComp_lit, refl_step]
  cases h : w ((refl c).step (f6 e)) with
  | air => rfl
  | solid => simp only [fB]; rw [← refl_step]; exact strongPowered_mirror w st (c.step e)
  | dust => rfl
  | torch a =>
    simp only [fB, fA_dir]
    rcases a with _|d <;> (try cases d) <;> cases e <;> rfl
  | repeater d => simp only [fB]; cases d <;> cases e <;> rfl
  | switch a => rfl

/-- `[east, west, north, south]` is a permutation of `[east, west, south, north]`. -/
theorem all4_perm : (Dir4.all.map f4).Perm Dir4.all := by
  simp only [Dir4.all, List.map_cons, List.map_nil, f4]
  exact List.Perm.cons _ (List.Perm.cons _ (List.Perm.swap _ _ _))

theorem dustNeighbors_mirror (c : Pos) :
    ((dustNeighbors (mw w) c).map refl).Perm (dustNeighbors w (refl c)) := by
  unfold dustNeighbors
  let F : Dir4 → List Pos := fun d =>
      let n := (refl c).step4 d
      n :: (if (w n).isSolid then (if (w ((refl c).step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])
  have hL : (Dir4.all.flatMap fun d =>
      let n := c.step4 d
      n :: (if ((mw w) n).isSolid then (if ((mw w) (c.step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])).map refl = (Dir4.all.map f4).flatMap F := by
    rw [List.map_flatMap, List.flatMap_map]
    congr 1; funext d
    simp only [F, mw_apply, List.map_cons, refl_step4, refl_step, f6_up, isSolid_fB]
    cases h1 : (w ((refl c).step4 (f4 d))).isSolid <;> cases h2 : (w ((refl c).step .up)).isSolid <;>
      simp [refl_step4, refl_step, f6_up, f6_down]
  have hf : ∀ l : List Pos, (l.filter (fun p => (mw w p).isDust)).map refl =
      (l.map refl).filter (fun p => (w p).isDust) := by
    intro l
    rw [List.filter_map]
    congr 1
    apply List.filter_congr
    intro p _
    simp only [Function.comp_apply, mw_apply, isDust_fB]
  rw [hf, hL]
  exact ((all4_perm).flatMap_right F).filter _

theorem dustTarget_mirror (c : Pos) :
    dustTarget (mw w) (stComp st refl) c = dustTarget w st (refl c) := by
  have hd : Dir6.all.any (drivesDust (mw w) (stComp st refl) c) =
      Dir6.all.any (drivesDust w st (refl c)) := by
    rw [← any6 (drivesDust w st (refl c))]
    exact any_congr' (fun e _ => drivesDust_mirror w st c e)
  simp only [dustTarget, hd]
  have hfold : (dustNeighbors (mw w) c).foldl (fun m n => max m ((stComp st refl).level n - 1)) 0 =
      ((dustNeighbors (mw w) c).map refl).foldl (fun m n => max m (st.level n - 1)) 0 := by
    rw [List.foldl_map]; rfl
  rw [hfold, Mirror.foldl_max_perm (fun n => st.level n - 1) (dustNeighbors_mirror w c)]

theorem repeaterInput_mirror (r : Pos) (d : Dir4) :
    repeaterInput (mw w) (stComp st refl) r d = repeaterInput w st (refl r) (f4 d) := by
  unfold repeaterInput
  simp only [mw_apply, stComp_lit, stComp_level, refl_step4]
  cases h : w ((refl r).step4 (f4 d)) with
  | air => rfl
  | solid => simp only [fB]; rw [← refl_step4]; exact blockPowered_mirror w st (r.step4 d)
  | dust => rfl
  | torch a => rfl
  | repeater e => simp only [fB]; cases e <;> cases d <;> rfl
  | switch a => rfl

theorem cellSettled_mirror (input : Pos → Bool) (p : Pos) :
    cellSettled (mw w) (stComp st refl) (fun q => input (refl q)) p =
      cellSettled w st input (refl p) := by
  unfold cellSettled
  simp only [mw_apply, stComp_lit, stComp_level]
  cases h : w (refl p) with
  | air => rfl
  | solid => rfl
  | dust => simp only [fB]; rw [dustTarget_mirror]
  | torch a =>
    simp only [fB]
    rw [blockPowered_mirror, refl_step, fA_dir, f6_f6]
  | repeater d =>
    simp only [fB]
    rw [repeaterInput_mirror, f4_f4]
  | switch a => rfl

/-- **North–south mirror invariance of S0.** The `y ↦ -y` mirror image of a world
(north and south swapped in every torch, lever and repeater) has exactly the mirrored
settled states. -/
theorem settled_mirror_iff (input : Pos → Bool) :
    Settled (mw w) (stComp st refl) (fun q => input (refl q)) ↔ Settled w st input := by
  constructor
  · intro h p
    rw [← refl_refl p, ← cellSettled_mirror]
    exact h (refl p)
  · intro h p
    rw [cellSettled_mirror]
    exact h (refl p)

end Physics

theorem stComp_refl_refl (st : State) : stComp (stComp st refl) refl = st := by
  cases st
  simp only [stComp, refl_refl]

/-- A north–south mirrored world implements the same function, levers and reading
mirrored. -/
theorem implementsAll_mirror {X : Type} {w : World} {enc : X → Pos → Bool}
    {obs : State → Bool} {f : X → Bool} (h : ImplementsAll w enc obs f) :
    ImplementsAll (mw w) (fun x q => enc x (refl q)) (fun st => obs (stComp st refl)) f := by
  intro x
  obtain ⟨⟨s, hs0⟩, hall⟩ := h x
  refine ⟨⟨stComp s refl, (settled_mirror_iff w s (enc x)).2 hs0⟩, ?_⟩
  intro st hst
  have hst' : Settled w (stComp st refl) (enc x) := by
    rw [← settled_mirror_iff w _ (enc x), stComp_refl_refl]
    exact hst
  exact hall _ hst'

end MirrorY

/-! ### The 180° turn `(x, y) ↦ (-x, -y)` -/

namespace MirrorXY

/-- Every horizontal direction replaced by its opposite. -/
def fA : Attach → Attach
  | .floor => .floor
  | .wall d => .wall d.opposite

def fB : Block → Block
  | .torch a => .torch (fA a)
  | .repeater d => .repeater d.opposite
  | .switch a => .switch (fA a)
  | b => b

/-- The turn `(x, y, z) ↦ (-x, -y, z)`. -/
def refl (p : Pos) : Pos := ⟨-p.x, -p.y, p.z⟩

/-- The turned world. -/
def mw (w : World) : World := fun p => fB (w (refl p))

theorem refl_eq (p : Pos) : refl p = MirrorY.refl (Mirror.refl p) := rfl

theorem fB_eq (b : Block) : fB b = Mirror.fB (MirrorY.fB b) := by
  rcases b with _|_|_|(_|d)|d|(_|d) <;> (try cases d) <;> rfl

/-- The turn is the x mirror after the y mirror. -/
theorem mw_eq (w : World) : mw w = Mirror.mw (MirrorY.mw w) := by
  funext p
  simp only [mw, Mirror.mw, MirrorY.mw, fB_eq, refl_eq]

theorem stComp_eq (st : State) : stComp st refl = stComp (stComp st MirrorY.refl) Mirror.refl := rfl

theorem refl_refl (p : Pos) : refl (refl p) = p := by
  cases p; simp [refl]

/-- **180° turn invariance of S0.** -/
theorem settled_mirror_iff (w : World) (st : State) (input : Pos → Bool) :
    Settled (mw w) (stComp st refl) (fun q => input (refl q)) ↔ Settled w st input := by
  rw [mw_eq, stComp_eq]
  exact (Mirror.settled_mirror_iff (MirrorY.mw w) (stComp st MirrorY.refl)
    (fun q => input (MirrorY.refl q))).trans (MirrorY.settled_mirror_iff w st input)

theorem stComp_refl_refl (st : State) : stComp (stComp st refl) refl = st := by
  cases st
  simp only [stComp, refl_refl]

/-- A turned world implements the same function, levers and reading turned. -/
theorem implementsAll_mirror {X : Type} {w : World} {enc : X → Pos → Bool}
    {obs : State → Bool} {f : X → Bool} (h : ImplementsAll w enc obs f) :
    ImplementsAll (mw w) (fun x q => enc x (refl q)) (fun st => obs (stComp st refl)) f := by
  intro x
  obtain ⟨⟨s, hs0⟩, hall⟩ := h x
  refine ⟨⟨stComp s refl, (settled_mirror_iff w s (enc x)).2 hs0⟩, ?_⟩
  intro st hst
  have hst' : Settled w (stComp st refl) (enc x) := by
    rw [← settled_mirror_iff w _ (enc x), stComp_refl_refl]
    exact hst
  exact hall _ hst'

end MirrorXY

end RedstoneFormal.Domain
