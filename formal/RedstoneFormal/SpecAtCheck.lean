import RedstoneFormal.SpecWireInst

/-!
# Pinned S0 layout certificates

A target supplies the specification and a proved wire bound independently of the
layout. The hints are untrusted. The local stage test covers every possible feed,
including both stair directions, without a quadratic scan of the occupied cells.
-/

namespace RedstoneFormal.Spec.Pinned

open Physics Domain Geo Search Search.Core Search.Lib

def nearby (s : Pos) : List Pos :=
  Dir6.all.map s.step ++ Dir4.all.flatMap fun d =>
    [(s.step4 d).step .up, (s.step4 d).step .down]

theorem nearby_of_feed {w : World} {s t : Pos} {f : Source} {j : Sink}
    (h : feeds w s t f j = true) : t ∈ nearby s := by
  apply Classical.byContradiction
  intro hn
  have face (d : Dir6) : (t == s.step d) = false := by
    apply Bool.eq_false_iff.mpr
    intro he
    exact hn (List.mem_append_left _ (List.mem_map.2
      ⟨d, by cases d <;> simp [Dir6.all], (beq_pos.mp he).symm⟩))
  have side (d : Dir4) : (t == s.step4 d) = false := face d.toDir6
  have stair (d : Dir4) (e : Dir6) (he : e = .up ∨ e = .down) :
      t ≠ (s.step4 d).step e := by
    intro heq
    exact hn (List.mem_append_right _ (List.mem_flatMap.2
      ⟨d, by cases d <;> simp [Dir4.all], by rcases he with rfl | rfl <;> simp [heq]⟩))
  have up (d : Dir4) : (t == (s.step4 d).step .up) = false :=
    Bool.eq_false_iff.mpr fun he => stair d _ (.inl rfl) (beq_pos.mp he)
  have down (d : Dir4) : (s == (t.step4 d).step .up) = false := by
    apply Bool.eq_false_iff.mpr
    intro he
    apply stair d.opposite _ (.inr rfl)
    rw [beq_pos.mp he]
    cases t; cases d <;> simp [Pos.step4, Dir4.opposite, Dir4.toDir6, Pos.step]
  cases f <;> cases j <;> cases hs : w s <;>
    simp [feeds, hs, side, face, up, down, List.any_eq_true] at h

def stageOK (w : World) (nz : List Pos) (σ : Pos → Nat) : Bool :=
  torchStagedCheck w nz σ && nz.all fun s => (nearby s).all fun t =>
    allSources.all fun f => allSinks.all fun j =>
      !feeds w s t f j || (decide (σ s ≤ σ t) && (j != .repeater || decide (σ s < σ t)))

theorem stageOK_sound {w : World} {nz : List Pos} {σ : Pos → Nat}
    (fin : FiniteWorld w nz) (sup : Support w) (h : stageOK w nz σ = true) :
    GateAcyclic w σ := by
  simp only [stageOK, Bool.and_eq_true, List.all_eq_true] at h
  refine ⟨?_, torchStaged_of_check fin h.1⟩
  intro s t f j hf
  have hh := h.2 s (feeds_mem fin sup hf).1 t (nearby_of_feed hf)
    f (mem_allSources f) j (mem_allSinks j)
  simp [hf] at hh
  exact ⟨hh.1, fun hj => hh.2.resolve_left (not_not_intro hj)⟩

/-- A specification chosen by the checker, never read from certificate hints. -/
structure Target where
  I : Instance
  lev : Nat → Pos
  out : Nat → Pos
  ld : Nat → Option Dir6
  od : Nat → Option Dir6
  lower : Nat
  periodic : Periodic I
  wire : ∀ {w}, SpecAtK I lev out ld od w → lower ≤ blocks w I.box.cells

/-- Each row uses one value per cell, a level for dust and a bit for gates. -/
structure Cert where
  layout : Array Block
  count : Nat
  stages : Array Nat
  rows : Array (Array Nat)

def read (b : Box) (a : Array Nat) (p : Pos) : Nat :=
  if b.contains p then a.getD (cellIdx b p) 0 else 0

def rowState (b : Box) (a : Array Nat) : State :=
  ⟨fun p => read b a p == 1, read b a⟩

def mountOK (b : Block) (d : Option Dir6) : Bool :=
  d == none || mountDir b == d

theorem mountOK_sound {b : Block} {d : Option Dir6} (h : mountOK b d = true)
    {e : Dir6} (he : d = some e) : mountDir b = some e := by
  simpa [mountOK, he] using h

def pinsOK (t : Target) (w : World) (nz : List Pos) : Bool :=
  let ks := List.range t.I.n
  (ks.all fun k => switchB (w (t.lev k)) && mountOK (w (t.lev k)) (t.ld k) &&
    ks.all fun l => t.lev k != t.lev l || k == l) &&
  (nz.all fun p => !switchB (w p) || ks.any fun k => p == t.lev k) &&
  (List.range t.I.outs.length).all fun j =>
    outB (w (t.out j)) && mountOK (w (t.out j)) (t.od j)

/-- Reject noncanonical encodings too, including changes on inert cells. -/
def canonical (b : Box) (w : World) (a : Array Nat) : Bool :=
  b.cells.all fun p =>
    let v := read b a p
    match w p with
    | .air | .solid => v == 0
    | .dust => decide (v ≤ 15)
    | _ => decide (v ≤ 1)

def rowsOK (t : Target) (w : World) (nz : List Pos) (rows : Array (Array Nat)) : Bool :=
  rows.size == 2 ^ t.I.n && (List.range (2 ^ t.I.n)).all fun x =>
    let a := rows.getD x #[]
    let s := rowState t.I.box a
    a.size == t.I.box.size && canonical t.I.box w a &&
    settledOn w s (pinEnc t.I.n t.lev x) nz &&
    (List.finRange t.I.outs.length).all fun j => obsAt w (t.out j.val) s == t.I.outs[j] x

def check (t : Target) (c : Cert) : Bool :=
  let b := t.I.box
  let w := arrWorld b c.layout
  let nz := nonAir b w
  c.layout.size == b.size && c.stages.size == b.size && nz.length == c.count &&
    supportCheck w nz && pinsOK t w nz && stageOK w nz (read b c.stages) && rowsOK t w nz c.rows

/-- A passing certificate realizes the pinned instance in every settled state.
The same world attains the reported count and satisfies the target's wire bound. -/
theorem check_sound {t : Target} {c : Cert} (h : check t c = true) :
    let w := arrWorld t.I.box c.layout
    SpecAtK t.I t.lev t.out t.ld t.od w ∧
      t.lower ≤ blocks w t.I.box.cells ∧ blocks w t.I.box.cells = c.count := by
  let w := arrWorld t.I.box c.layout
  have outside : ∀ p, t.I.box.contains p = false → w p = .air := by
    intro p hp
    simp [w, arrWorld, hp]
  have fin : FiniteWorld w t.I.box.cells := by
    intro p hp
    apply outside
    cases hc : t.I.box.contains p
    · rfl
    · exact absurd (Box.mem_cells_of_contains hc) hp
  have nz := nonAir_fin fin
  simp only [check, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨-, -⟩, count⟩, hs⟩, pins⟩, stage⟩, rows⟩ := h
  have sup := support_of_check nz hs
  have ga := stageOK_sound nz sup stage
  have st := staged_of_gateAcyclic sup nz ga
  simp only [pinsOK, Bool.and_eq_true, List.all_eq_true, List.mem_range,
    Bool.or_eq_true, List.any_eq_true, bne_iff_ne, beq_iff_eq] at pins
  obtain ⟨⟨levers, only⟩, outs⟩ := pins
  suffices ok : SpecAtK t.I t.lev t.out t.ld t.od w from ⟨ok, t.wire ok, count⟩
  refine ⟨⟨outside, sup, ⟨_, ga⟩, ?_, ?_, ?_, ?_⟩,
    fun k _ hk => mountOK_sound (levers k hk).1.2,
    fun j _ hj => mountOK_sound (outs j hj).2⟩
  · intro k hk
    have hl : switchB (w (t.lev k)) = true := (levers k hk).1.1
    cases hw : w (t.lev k) with
    | switch a => exact ⟨a, rfl⟩
    | _ => rw [hw] at hl; cases hl
  · intro p a ha
    have hm : p ∈ nonAir t.I.box w := by
      apply Classical.byContradiction
      intro hn
      rw [nz p hn] at ha
      cases ha
    exact (only p hm).resolve_left (by change ¬ (!switchB (w p)) = true; simp [ha, switchB])
  · intro k l hk hl he
    exact ((levers k hk).2 l hl).resolve_left (fun hne => hne he)
  · intro j hj
    have ho : outB (w (t.out j)) = true := (outs j hj).1
    refine ⟨outCell_of_outB ho, fun x => ⟨settled_exists nz (st _), fun s hsett => ?_⟩⟩
    simp only [rowsOK, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq] at rows
    have hx : x % 2 ^ t.I.n < 2 ^ t.I.n := Nat.mod_lt _ (Nat.two_pow_pos _)
    obtain ⟨⟨-, hrow⟩, hobs⟩ := rows.2 _ hx
    have hmod : Settled w s (pinEnc t.I.n t.lev (x % 2 ^ t.I.n)) := by
      refine settled_congr_input (fun p _ _ => ?_) hsett
      rw [Bool.eq_iff_iff]
      simp only [pinEnc, List.any_eq_true, List.mem_range, Bool.and_eq_true]
      constructor <;> rintro ⟨i, hi, he, hb⟩ <;>
        exact ⟨i, hi, he, by simpa [Nat.testBit_mod_two_pow, hi] using hb⟩
    obtain ⟨hg, hd⟩ := settled_unique nz (st _) hmod (settled_of_settledOn nz hrow)
    rw [obsAt_eq ho hg hd, t.periodic _ (List.getElem_mem hj) x]
    exact hobs ⟨j, hj⟩ (by simp)

open WireInst

private theorem adder2_periodic (b : Box) : Periodic ⟨b, 4, adderOuts 2⟩ := by
  intro f hf x
  simp only [adderOuts, List.mem_map] at hf
  obtain ⟨j, _, rfl⟩ := hf
  change ((x % 4) + (x / 4) % 4).testBit j = ((x % 16 % 4) + (x % 16 / 4) % 4).testBit j
  congr 1
  omega

/-- The fixture name selects functions, pins, mounts and a proved lower bound.
The certificate cannot substitute a different set of output masks. -/
def target? (name : String) (b : Box) : Option Target :=
  let fa := ttInst b 3 [150, 232]
  let dec := ttInst b 4 [1005, 927, 1019, 877, 325, 881, 892]
  match name with
  | "fa-exopt-62" => some ⟨fa, faExopt.lev, faExopt.out, faExopt.ld, faExopt.od, 14,
      ttInst_periodic _ _ _, faExopt.wire⟩
  | "fa-ex13x7-109" => some ⟨fa, faEx13x7.lev, faEx13x7.out, faEx13x7.ld, faEx13x7.od, 20,
      ttInst_periodic _ _ _, faEx13x7.wire⟩
  | "dec-native-350" => some ⟨dec, decNative.lev, decNative.out, decNative.ld, decNative.od, 21,
      ttInst_periodic _ _ _, decNative.wire⟩
  | "dec-matrix-2627" => some ⟨dec, pfDecMatrix_2627.lev, pfDecMatrix_2627.out,
      pfDecMatrix_2627.ld, pfDecMatrix_2627.od, 119, ttInst_periodic _ _ _, pfDecMatrix_2627.wire⟩
  | "dec-voxel-2254" => some ⟨dec, pfDecVoxel_2254.lev, pfDecVoxel_2254.out,
      pfDecVoxel_2254.ld, pfDecVoxel_2254.od, 116, ttInst_periodic _ _ _, pfDecVoxel_2254.wire⟩
  | "adder2-643" => some ⟨⟨b, 4, adderOuts 2⟩, adder2.lev, adder2.out, adder2.ld, adder2.od, 82,
      adder2_periodic b, adder2.wire⟩
  | _ => none

end RedstoneFormal.Spec.Pinned
