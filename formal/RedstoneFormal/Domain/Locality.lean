import RedstoneFormal.Uniqueness
import RedstoneFormal.Tick

/-!
# Domain theory: locality and non-interference

Layer (B) of `docs/formal_layers_plan.md`: properties of the physical semantics
(`Physics.lean`, S0), stated without Φ, an encoding or a solver.

* **Read radius.** Whether a cell is settled depends only on the blocks within
  Manhattan distance 4 of it (`cellSettled_local`), and on the state only at the
  gates and dust of the world (`cellSettled_congr_state`). The radius is an upper
  bound read off the rules (torch → support → dust beside it → that dust's
  connection test, which looks one block up or down beyond its neighbour); it
  is not shown to be tight.
* **Interface.** The *halo* of a region is everything within distance 4 of it.
  A region's settledness depends only on the world in its halo and on the state
  of the components there (`settledOn_local`): what a neighbour can do to a
  region goes through the neighbour's cells inside that halo, and nothing else.
* **Non-interference.** If every cell of region `A` is at distance ≥ 5 from every
  cell of region `B`, and the world is air outside `A ∪ B`, then the settled
  states of the whole are exactly the states settled for both parts
  (`settled_split`), and any settled states of the two parts, chosen
  independently, combine into a settled state of the whole (`settled_merge`).

Assumptions are those of S0 (no quasi-connectivity, no repeater locking, no
burnout, no comparators or observers; see `Physics.lean`). Quasi-connectivity
in Minecraft lets pistons and droppers read power two blocks away; those blocks
are not in S0, so the radius here says nothing about them.
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-- Manhattan distance. -/
def dist1 (p q : Pos) : Nat :=
  (p.x - q.x).natAbs + (p.y - q.y).natAbs + (p.z - q.z).natAbs

/-- Two worlds agree within distance `r` of `p`. -/
def AgreeNear (r : Nat) (p : Pos) (w w' : World) : Prop :=
  ∀ q, dist1 p q ≤ r → w q = w' q

theorem dist1_step (p : Pos) (e : Dir6) (q : Pos) : dist1 p q ≤ dist1 (p.step e) q + 1 := by
  cases e <;> simp only [dist1, Pos.step] <;> omega

theorem dist1_step4 (p : Pos) (d : Dir4) (q : Pos) : dist1 p q ≤ dist1 (p.step4 d) q + 1 := by
  cases d <;> simp only [dist1, Pos.step4, Pos.step, Dir4.toDir6] <;> omega

theorem dist1_self (p : Pos) : dist1 p p = 0 := by simp [dist1]

theorem AgreeNear.step {r : Nat} {p : Pos} {w w' : World} (h : AgreeNear (r + 1) p w w')
    (e : Dir6) : AgreeNear r (p.step e) w w' :=
  fun q hq => h q (by have := dist1_step p e q; have := hq; omega)

theorem AgreeNear.step4 {r : Nat} {p : Pos} {w w' : World} (h : AgreeNear (r + 1) p w w')
    (d : Dir4) : AgreeNear r (p.step4 d) w w' :=
  fun q hq => h q (by have := dist1_step4 p d q; have := hq; omega)

theorem AgreeNear.mono {r s : Nat} {p : Pos} {w w' : World} (h : AgreeNear s p w w')
    (hrs : r ≤ s) : AgreeNear r p w w' :=
  fun q hq => h q (by omega)

theorem AgreeNear.here {r : Nat} {p : Pos} {w w' : World} (h : AgreeNear r p w w') :
    w p = w' p :=
  h p (by simp [dist1_self])

/-! ## Each rule reads a bounded neighbourhood -/

section Local

variable {w w' : World} (st : State)

theorem conn_local {c : Pos} (h : AgreeNear 2 c w w') (d : Dir4) : conn w c d = conn w' c d := by
  have h1 := (h.mono (by omega : 0 ≤ 2)).here
  have h2 := (h.step4 d).here
  have h3 := (h.step .up).here
  have h4 := ((h.step4 d).step .up).here
  have h5 := ((h.step4 d).step .down).here
  simp only [conn, h1, h2, h3, h4, h5]

theorem points_local {c : Pos} (h : AgreeNear 2 c w w') (d : Dir4) :
    points w c d = points w' c d := by
  have h1 := h.here
  have hp : d.perp.all (fun p => !conn w c p) = d.perp.all (fun p => !conn w' c p) := by
    congr 1; funext p; rw [conn_local h p]
  simp only [points, h1, conn_local h d, hp]

theorem dustNeighbors_local {c : Pos} (h : AgreeNear 2 c w w') :
    dustNeighbors w c = dustNeighbors w' c := by
  unfold dustNeighbors
  have hf : (Dir4.all.flatMap fun d =>
      let n := c.step4 d
      n :: (if (w n).isSolid then (if (w (c.step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])) =
      (Dir4.all.flatMap fun d =>
      let n := c.step4 d
      n :: (if (w' n).isSolid then (if (w' (c.step .up)).isSolid then [] else [n.step .up])
            else [n.step .down])) := by
    congr 1; funext d
    simp only [(h.step4 d).here, (h.step .up).here]
  rw [hf]
  apply List.filter_congr
  intro q hq
  simp only [List.mem_flatMap] at hq
  obtain ⟨d, _, hq⟩ := hq
  have hn := h.step4 d
  simp only [List.mem_cons] at hq
  rcases hq with rfl | hq
  · rw [hn.here]
  · split at hq
    · split at hq
      · simp at hq
      · simp only [List.mem_singleton] at hq; subst hq; rw [(hn.step .up).here]
    · simp only [List.mem_singleton] at hq; subst hq; rw [(hn.step .down).here]

theorem strongPowered_local {b : Pos} (h : AgreeNear 1 b w w') :
    strongPowered w st b = strongPowered w' st b := by
  have h1 := h.here
  have h2 := (h.step .down).here
  have h3 : Dir4.all.any (fun d => w (b.step4 d) == .repeater d && st.lit (b.step4 d)) =
      Dir4.all.any (fun d => w' (b.step4 d) == .repeater d && st.lit (b.step4 d)) :=
    any_congr' (fun d _ => by rw [(h.step4 d).here])
  have h4 : Attach.all.any (fun a =>
        w (b.step a.dir.opposite) == .switch a && st.lit (b.step a.dir.opposite)) =
      Attach.all.any (fun a =>
        w' (b.step a.dir.opposite) == .switch a && st.lit (b.step a.dir.opposite)) :=
    any_congr' (fun a _ => by rw [(h.step a.dir.opposite).here])
  simp only [strongPowered, h1, h2, h3, h4]

theorem dustPowered_local {b : Pos} (h : AgreeNear 3 b w w') :
    dustPowered w st b = dustPowered w' st b := by
  have h1 := (h.mono (by omega : 0 ≤ 3)).here
  have h2 := (h.step .up).here
  have h3 : Dir4.all.any (fun d => points w (b.step4 d) d.opposite &&
        decide (st.level (b.step4 d) > 0)) =
      Dir4.all.any (fun d => points w' (b.step4 d) d.opposite &&
        decide (st.level (b.step4 d) > 0)) :=
    any_congr' (fun d _ => by rw [points_local (h.step4 d)])
  simp only [dustPowered, h1, h2, h3]

theorem blockPowered_local {b : Pos} (h : AgreeNear 3 b w w') :
    blockPowered w st b = blockPowered w' st b := by
  simp only [blockPowered, strongPowered_local st (h.mono (by omega)), dustPowered_local st h]

theorem drivesDust_local {c : Pos} (h : AgreeNear 2 c w w') (e : Dir6) :
    drivesDust w st c e = drivesDust w' st c e := by
  have hn := h.step e
  unfold drivesDust
  simp only
  rw [hn.here]
  split
  · rfl
  · rfl
  · rfl
  · exact strongPowered_local st hn
  · rfl

theorem dustTarget_local {c : Pos} (h : AgreeNear 2 c w w') :
    dustTarget w st c = dustTarget w' st c := by
  have hd : Dir6.all.any (drivesDust w st c) = Dir6.all.any (drivesDust w' st c) :=
    any_congr' (fun e _ => drivesDust_local st h e)
  simp only [dustTarget, hd, dustNeighbors_local h]

theorem repeaterInput_local {r : Pos} (h : AgreeNear 4 r w w') (d : Dir4) :
    repeaterInput w st r d = repeaterInput w' st r d := by
  have hn := h.step4 d
  unfold repeaterInput
  simp only
  rw [hn.here]
  split
  · rfl
  · rfl
  · rfl
  · rfl
  · exact blockPowered_local st hn
  · rfl

/-- **Read radius.** A cell's settledness reads the world within distance 4. -/
theorem cellSettled_local (input : Pos → Bool) {p : Pos} (h : AgreeNear 4 p w w') :
    cellSettled w st input p = cellSettled w' st input p := by
  unfold cellSettled
  rw [h.here]
  split
  · rfl
  · next a _ => rw [blockPowered_local st ((h.mono (by omega : 4 ≤ 4)).step a.dir)]
  · next d _ => rw [repeaterInput_local st h d]
  · rw [dustTarget_local st (h.mono (by omega))]
  · rfl

end Local

/-- **State congruence.** A cell's settledness reads the state only at the gates and
dust of the world, and the lever input only at the cell itself. -/
theorem cellSettled_congr_state {w : World} {a b : State} {i j : Pos → Bool}
    (hg : GateAgree w a b) (hd : DustAgree w a b) {p : Pos} (hi : i p = j p) :
    cellSettled w a i p = cellSettled w b j p := by
  unfold cellSettled
  split
  next t heq => rw [hg p (by simp [isGate, heq]), hi]
  next t heq => rw [hg p (by simp [isGate, heq]), blockPowered_congr hg hd]
  next d heq => rw [hg p (by simp [isGate, heq]), repeaterInput_congr hg hd]
  next heq => rw [hd p (by simp [heq, Block.isDust]), dustTarget_congr hg hd]
  next => rfl

/-! ## Regions, halos and the interface -/

/-- Settled on the cells of a region. -/
def SettledOn (w : World) (st : State) (input : Pos → Bool) (A : List Pos) : Prop :=
  ∀ p ∈ A, cellSettled w st input p = true

/-- The halo of `A`: everything within distance 4 of a cell of `A`. -/
def InHalo (A : List Pos) (q : Pos) : Prop :=
  ∃ a ∈ A, dist1 a q ≤ 4

/-- **Interface lemma.** Whether `A` is settled depends only on the world inside its
halo. With `cellSettled_congr_state`, a neighbour affects `A` only through the
blocks and component states it places inside the halo. -/
theorem settledOn_local {w w' : World} {st : State} {input : Pos → Bool} {A : List Pos}
    (h : ∀ q, InHalo A q → w q = w' q) :
    SettledOn w st input A ↔ SettledOn w' st input A := by
  constructor
  · intro hs p hp
    rw [← cellSettled_local st input (fun q hq => h q ⟨p, hp, hq⟩)]
    exact hs p hp
  · intro hs p hp
    rw [cellSettled_local st input (fun q hq => h q ⟨p, hp, hq⟩)]
    exact hs p hp

/-- Two regions are separated: every pair of cells is at distance at least 5. -/
def Separated (A B : List Pos) : Prop :=
  ∀ a ∈ A, ∀ b ∈ B, 5 ≤ dist1 a b

/-- The world restricted to a region: air outside it. -/
def restrict (w : World) (A : List Pos) : World :=
  fun q => if q ∈ A then w q else .air

theorem Separated.not_mem {A B : List Pos} (hs : Separated A B) {q : Pos} (hA : q ∈ A) :
    q ∉ B := fun hB => by have := hs q hA q hB; simp [dist1_self] at this

/-- Inside the halo of `A`, the world agrees with its restriction to `A`. -/
theorem restrict_agree {w : World} {A B : List Pos} (hfin : FiniteWorld w (A ++ B))
    (hs : Separated A B) {p : Pos} (hp : p ∈ A) : AgreeNear 4 p w (restrict w A) := by
  intro q hq
  unfold restrict
  by_cases hqA : q ∈ A
  · simp [hqA]
  · simp only [hqA, ite_false]
    apply hfin q
    simp only [List.mem_append, not_or]
    refine ⟨hqA, fun hqB => ?_⟩
    have := hs p hp q hqB
    omega

theorem Separated.symm {A B : List Pos} (hs : Separated A B) : Separated B A := by
  intro b hb a ha
  have := hs a ha b hb
  simp only [dist1] at this ⊢
  omega

/-- **Non-interference (split).** For separated regions, a state is settled for the
whole world iff it is settled for each region on its own. -/
theorem settled_split {w : World} {A B : List Pos} (hfin : FiniteWorld w (A ++ B))
    (hs : Separated A B) {st : State} {input : Pos → Bool} :
    Settled w st input ↔ Settled (restrict w A) st input ∧ Settled (restrict w B) st input := by
  have hfin' : FiniteWorld w (B ++ A) := fun q hq =>
    hfin q (by simp only [List.mem_append, not_or] at hq ⊢; exact ⟨hq.2, hq.1⟩)
  have outside : ∀ (C : List Pos) (p : Pos), p ∉ C →
      cellSettled (restrict w C) st input p = true := by
    intro C p hp
    simp [cellSettled, restrict, hp]
  constructor
  · intro h
    refine ⟨fun p => ?_, fun p => ?_⟩
    · by_cases hp : p ∈ A
      · rw [← cellSettled_local st input (restrict_agree hfin hs hp)]; exact h p
      · exact outside A p hp
    · by_cases hp : p ∈ B
      · rw [← cellSettled_local st input (restrict_agree hfin' hs.symm hp)]; exact h p
      · exact outside B p hp
  · rintro ⟨hA, hB⟩ p
    by_cases hpA : p ∈ A
    · rw [cellSettled_local st input (restrict_agree hfin hs hpA)]; exact hA p
    · by_cases hpB : p ∈ B
      · rw [cellSettled_local st input (restrict_agree hfin' hs.symm hpB)]; exact hB p
      · have : w p = .air := hfin p (by simp [hpA, hpB])
        simp [cellSettled, this]

/-- Combine two states (and two inputs): `A`'s values on `A`, `B`'s elsewhere. -/
def mergeState (A : List Pos) (a b : State) : State :=
  ⟨fun q => if q ∈ A then a.lit q else b.lit q,
   fun q => if q ∈ A then a.level q else b.level q⟩

def mergeInput (A : List Pos) (i j : Pos → Bool) : Pos → Bool :=
  fun q => if q ∈ A then i q else j q

/-- **Non-interference (merge).** Settled states of two separated regions, chosen
independently, combine into a settled state of the whole world. -/
theorem settled_merge {w : World} {A B : List Pos} (hfin : FiniteWorld w (A ++ B))
    (hs : Separated A B) {a b : State} {i j : Pos → Bool}
    (ha : Settled (restrict w A) a i) (hb : Settled (restrict w B) b j) :
    Settled w (mergeState A a b) (mergeInput A i j) := by
  apply (settled_split hfin hs).2
  have hgate : ∀ (C : List Pos) {q : Pos}, isGate (restrict w C) q = true → q ∈ C := by
    intro C q hq
    by_cases hqC : q ∈ C
    · exact hqC
    · simp [isGate, restrict, hqC] at hq
  have hdust : ∀ (C : List Pos) {q : Pos}, (restrict w C q).isDust = true → q ∈ C := by
    intro C q hq
    by_cases hqC : q ∈ C
    · exact hqC
    · simp [restrict, hqC, Block.isDust] at hq
  have outside : ∀ (C : List Pos) (st : State) (inp : Pos → Bool) (p : Pos), p ∉ C →
      cellSettled (restrict w C) st inp p = true := by
    intro C st inp p hp
    simp [cellSettled, restrict, hp]
  refine ⟨fun p => ?_, fun p => ?_⟩
  · by_cases hp : p ∈ A
    · rw [cellSettled_congr_state (b := a) (j := i)
        (fun q hq => by simp [mergeState, hgate A hq])
        (fun q hq => by simp [mergeState, hdust A hq])
        (by simp [mergeInput, hp])]
      exact ha p
    · exact outside A _ _ p hp
  · by_cases hp : p ∈ B
    · have nA : ∀ q, q ∈ B → q ∉ A := fun q hq hqA => hs.not_mem hqA hq
      rw [cellSettled_congr_state (b := b) (j := j)
        (fun q hq => by simp [mergeState, nA q (hgate B hq)])
        (fun q hq => by simp [mergeState, nA q (hdust B hq)])
        (by simp [mergeInput, nA p hp])]
      exact hb p
    · exact outside B _ _ p hp

/-! ## Separation 2 is not enough

A dust cell's connection test looks diagonally one block down. In the world
below a torch `t` stands on block `b`; dust `c` beside `b` is fed by a lever and
points into `b`, so the torch is off. A single dust block `x` placed diagonally
below `c` — distance 2 from `c`, at least 2 from every cell of `A` — bends `c`
toward itself, `c` stops pointing into `b`, and the torch's settledness flips.
So the minimal separation lies between 3 and 5; 5 is proved sufficient. -/

namespace Interference

def t : Pos := ⟨0, 0, 1⟩
def b : Pos := ⟨0, 0, 0⟩
def c : Pos := ⟨1, 0, 0⟩
def lev : Pos := ⟨2, 0, 0⟩
def x : Pos := ⟨1, 1, -1⟩

def A : List Pos := [t, b, c, lev]
def B : List Pos := [x]

def w : World := fun q =>
  if q = t then .torch .floor else if q = b then .solid else if q = c then .dust
  else if q = lev then .switch .floor else if q = x then .dust else .air

/-- Lever on, `c` at 15, torch off. -/
def st : State := ⟨fun q => q = lev, fun q => if q = c then 15 else 0⟩

theorem distance_two : ∀ a ∈ A, ∀ y ∈ B, 2 ≤ dist1 a y := by decide

theorem settled_without_x : cellSettled (restrict w A) st (fun _ => true) t = true := by decide

theorem unsettled_with_x : cellSettled w st (fun _ => true) t = false := by decide

end Interference

end RedstoneFormal.Domain
