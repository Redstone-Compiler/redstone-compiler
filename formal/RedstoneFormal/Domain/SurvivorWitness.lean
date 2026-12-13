import RedstoneFormal.Domain.GeoTightMerged

/-!
# Witness layouts from enumerator survivors (track W, `docs/survivor_witness.md`)

A generic checker for concrete witness layouts, so that each witness the Rust embedder
(`spec_search/survivor_embed.rs`) finds is one short block. A witness `Wit` lists its cells with
their block, class mask (bit `k` = case `k`) and `GateAcyclic` stage. The state of case `q`
is read off the classes: a torch, repeater or lever is lit, and a dust is at level 15, when
its class has bit `q mod cases`.

`Wit.certified_of_check` turns one Boolean check (evaluated by kernel `decide`) into
`Wit.Certified`: the S0 placement rules (`Support`), a settled state in every case, the
outputs and levers show their masks in every case, `GateAcyclic`, the block count, and
(by `Geo.physical_merged`) the eager merged Φ, the per-case dust clause of
`lazy_dust_merge` and foundedness in every case. This is the pattern of
`TightM.Witness` (`GeoTightMerged.lean`) packaged once.
-/

namespace RedstoneFormal.Domain.SurvivorWitness

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain

/-- `rank_levels = stage_levels = 24`, merged dust (`lazy_dust_merge`), as `TightM.Witness.mxCfg`. -/
def witCfg : OrderConfig := ⟨24, 24, true⟩

/-- A witness layout: `(position, block, class mask, stage)` rows and the case count. -/
structure Wit where
  rows : List (Pos × Block × Nat × Nat)
  cases : Nat

namespace Wit

variable (W : Wit)

def blocks : List (Pos × Block) := W.rows.map fun r => (r.1, r.2.1)

def w : World := World.ofList W.blocks

def cells : List Pos := W.blocks.map (·.1)

def cls (p : Pos) : Nat := ((W.rows.find? (·.1 == p)).map (·.2.2.1)).getD 0

def stage (p : Pos) : Nat := ((W.rows.find? (·.1 == p)).map (·.2.2.2)).getD 0

/-- The class bit of case `q` (cases repeat with period `cases`). -/
def on (q : Nat) (p : Pos) : Bool := (W.cls p).testBit (q % W.cases)

def st (q : Nat) : State where
  lit p := W.on q p
  level p := if W.on q p then 15 else 0

def inp (q : Nat) : Pos → Bool := (W.st q).lit

/-! ## The finite checks -/

def settledCheck : Bool :=
  (List.range W.cases).all fun q => settledOn W.w (W.st q) (W.inp q) W.cells

/-- Dust feeding dust has the same class (so no level decays to 0 along it). -/
def noDecayCheck : Bool :=
  W.cells.all fun s => W.cells.all fun t => !feeds W.w s t .dust .dust || W.cls s == W.cls t

/-- Every dust and repeater has an incoming relation. -/
def wireFedCheck : Bool :=
  W.cells.all fun c =>
    match W.w c with
    | .dust | .repeater _ => W.cells.any fun s => allSources.any fun f =>
        feeds W.w s c f .dust || feeds W.w s c f .repeater
    | _ => true

def stageCheck : Bool := W.rows.all fun r => decide (r.2.2.2 ≤ witCfg.stageLevels)

/-- Cell `p` shows mask `m` in every case. -/
def shows (p : Pos) (m : Nat) : Bool :=
  (List.range W.cases).all fun q => physPw W.w (W.st q) p == m.testBit q

/-- Everything `Certified` needs, as one Boolean. -/
def check (shown : List (Pos × Nat)) (n : Nat) : Bool :=
  decide (0 < W.cases) && supportCheck W.w W.cells && W.settledCheck &&
    gateAcyclicCheck W.w W.cells W.stage && W.stageCheck && W.wireFedCheck &&
    W.noDecayCheck && shown.all (fun o => W.shows o.1 o.2) &&
    decide (Domain.blocks W.w W.cells = n)

/-- A certified witness: S0 physics, the shown masks, the block count and the merged Φ. -/
structure Certified (shown : List (Pos × Nat)) (n : Nat) : Prop where
  support : Support W.w
  settled : ∀ q, Settled W.w (W.st q) (W.inp q)
  gateAcyclic : GateAcyclic W.w W.stage
  shows : ∀ o ∈ shown, ∀ q, q < W.cases → physPw W.w (W.st q) o.1 = o.2.testBit q
  blocks : Domain.blocks W.w W.cells = n
  mergedPhi :
    EagerPhi Mode.mergedDust witCfg (kindsOf W.w) (torchesOf W.w)
        (toElectrical W.w (fun q => physPw W.w (W.st q))) (physJ W.w W.stage) ∧
      DustCovered W.w (fun q => physPw W.w (W.st q)) ∧
      ∀ q, Founded (strongGraph (toElectrical W.w (fun q => physPw W.w (W.st q)))
        (kindsOf W.w) (torchesOf W.w))
        ((toElectrical W.w (fun q => physPw W.w (W.st q))).powered q)

/-! ## From the checks to the properties -/

theorem fin : FiniteWorld W.w W.cells := finite_ofList W.blocks

theorem on_mod (q : Nat) (p : Pos) : W.on (q % W.cases) p = W.on q p := by
  simp [on]

theorem st_mod (q : Nat) : W.st (q % W.cases) = W.st q := by
  simp only [st, on_mod]

theorem settled_of (hc : 0 < W.cases) (h : W.settledCheck = true) :
    ∀ q, Settled W.w (W.st q) (W.inp q) := by
  intro q
  have hq : q % W.cases ∈ List.range W.cases := List.mem_range.2 (Nat.mod_lt _ hc)
  have := List.all_eq_true.1 h _ hq
  simp only [inp, W.st_mod] at this
  exact settled_of_settledOn W.fin this

theorem noDecay_of (hS : Support W.w) (h : W.noDecayCheck = true) (q : Nat) :
    NoDecay W.w (W.st q) := by
  intro s t hf hs
  obtain ⟨hsm, htm⟩ := feeds_mem W.fin hS hf
  have := List.all_eq_true.1 (List.all_eq_true.1 h s hsm) t htm
  simp only [hf, Bool.not_true, Bool.false_or, beq_iff_eq] at this
  have hon : W.on q s = W.on q t := by simp [on, this]
  simp only [st] at hs ⊢
  rw [← hon]
  exact hs

theorem level_le (q : Nat) (p : Pos) : (W.st q).level p ≤ 15 := by
  simp only [st]
  split <;> omega

theorem wireFed_of (h : W.wireFedCheck = true) : WireFed W.w := by
  intro c hc
  have hmem : c ∈ W.cells := by
    refine Classical.byContradiction fun hn => ?_
    have hair := W.fin c hn
    rcases hc with hc | ⟨d, hc⟩ <;> rw [hair] at hc <;> cases hc
  have hc' := List.all_eq_true.1 h c hmem
  have hany : (W.cells.any fun s => allSources.any fun f =>
      feeds W.w s c f .dust || feeds W.w s c f .repeater) = true := by
    rcases hc with hc | ⟨d, hc⟩ <;> simpa [hc] using hc'
  obtain ⟨s, _, hs⟩ := List.any_eq_true.1 hany
  obtain ⟨f, _, hf⟩ := List.any_eq_true.1 hs
  simp only [Bool.or_eq_true] at hf
  rcases hf with hf | hf
  · exact ⟨s, f, .dust, by decide, hf⟩
  · exact ⟨s, f, .repeater, by decide, hf⟩

theorem stage_le (h : W.stageCheck = true) (c : Pos) : W.stage c ≤ witCfg.stageLevels := by
  unfold stage
  cases hf : W.rows.find? (·.1 == c) with
  | none => exact Nat.zero_le _
  | some r =>
    have := List.all_eq_true.1 h r (List.mem_of_find?_eq_some hf)
    simpa using this

theorem certified_of_check {shown : List (Pos × Nat)} {n : Nat} (h : W.check shown n = true) :
    W.Certified shown n := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨hc, hsup⟩, hset⟩, hga⟩, hsl⟩, hwf⟩, hnd⟩, hsh⟩, hn⟩ := h
  have hS := support_of_check W.fin hsup
  have hacyc := gateAcyclic_of_check W.fin hS hga
  refine ⟨hS, W.settled_of hc hset, hacyc, ?_, hn, ?_⟩
  · intro o ho q hq
    have := List.all_eq_true.1 (List.all_eq_true.1 hsh o ho) q (List.mem_range.2 hq)
    simpa using this
  · exact physical_merged hS hacyc rfl (W.stage_le hsl) (W.wireFed_of hwf) (W.settled_of hc hset)
      (W.noDecay_of hS hnd) W.level_le

end Wit

/-! ## The witness of `TightM.Witness` through the generic checker

A regression for the checker: the hand-built 14-block merged XOR2 layout
(`GeoTightMerged.lean`) is certified by one `decide`. Case bit 0 is lever `a` (class
`0xa`), bit 1 lever `b` (`0xc`); the output dust `⟨0, 0, 1⟩` shows `0x6`. -/

def xor14 : Wit where
  rows :=
    [ (⟨0, 0, 0⟩, .solid, 6, 2), (⟨0, 0, 1⟩, .dust, 6, 2), (⟨0, 0, 2⟩, .torch (.wall .east), 2, 2),
      (⟨1, 0, 2⟩, .solid, 13, 1), (⟨1, 0, 3⟩, .dust, 13, 1), (⟨0, 1, 1⟩, .torch (.wall .north), 4, 2),
      (⟨0, 2, 1⟩, .solid, 11, 1), (⟨0, 2, 2⟩, .dust, 11, 1), (⟨1, 1, 2⟩, .solid, 10, 0),
      (⟨1, 1, 3⟩, .torch .floor, 5, 1), (⟨1, 2, 2⟩, .switch (.wall .south), 10, 0),
      (⟨0, 1, 3⟩, .solid, 12, 0), (⟨0, 2, 3⟩, .torch (.wall .south), 3, 1),
      (⟨0, 0, 3⟩, .switch (.wall .north), 12, 0) ]
  cases := 4

theorem xor14_certified :
    xor14.Certified [(⟨0, 0, 1⟩, 6), (⟨1, 2, 2⟩, 10), (⟨0, 0, 3⟩, 12)] 14 :=
  xor14.certified_of_check (by decide)

/-! ## Witnesses found by the survivor embedder (`spec_search/survivor_embed.rs`)

Each layout is the first hit of the embedder on a survivor of `geo_bound` at the
instance's lower bound (`docs/survivor_witness.md`). The shown list is the output cell
first, then the levers. Case bit `i` is input `i` of the netlist (`NorNetlist::input_names`), so lever masks are `0xa, 0xc` (two inputs) and
`0xaa, 0xcc, 0xf0` (three inputs). `muxD18` was found in default mode (no merged dust). -/

def xnor15 : Wit where
  rows :=
    [ (⟨0, 0, 0⟩, .torch (.wall .east), 9, 3),
      (⟨1, 0, 0⟩, .solid, 6, 2),
      (⟨1, 0, 1⟩, .dust, 6, 2),
      (⟨1, 1, 1⟩, .torch (.wall .north), 2, 2),
      (⟨1, 2, 1⟩, .solid, 13, 1),
      (⟨0, 0, 2⟩, .solid, 11, 1),
      (⟨1, 0, 2⟩, .torch (.wall .west), 4, 2),
      (⟨0, 1, 2⟩, .solid, 10, 0),
      (⟨0, 2, 2⟩, .torch (.wall .south), 5, 1),
      (⟨1, 2, 2⟩, .dust, 13, 1),
      (⟨0, 0, 3⟩, .dust, 11, 1),
      (⟨1, 0, 3⟩, .torch (.wall .north), 3, 1),
      (⟨0, 1, 3⟩, .switch .floor, 10, 0),
      (⟨1, 1, 3⟩, .solid, 12, 0),
      (⟨1, 2, 3⟩, .switch (.wall .south), 12, 0) ]
  cases := 4

theorem xnor15_certified : xnor15.Certified [(⟨0, 0, 0⟩, 9), (⟨0, 1, 3⟩, 10), (⟨1, 2, 3⟩, 12)] 15 :=
  xnor15.certified_of_check (by decide)

def and3_12 : Wit where
  rows :=
    [ (⟨0, 0, 0⟩, .torch (.wall .east), 128, 2),
      (⟨1, 0, 0⟩, .solid, 127, 1),
      (⟨2, 0, 0⟩, .solid, 240, 0),
      (⟨0, 1, 0⟩, .switch (.wall .east), 170, 0),
      (⟨1, 1, 0⟩, .solid, 170, 0),
      (⟨2, 1, 0⟩, .switch (.wall .south), 240, 0),
      (⟨0, 0, 1⟩, .torch (.wall .north), 51, 1),
      (⟨1, 0, 1⟩, .dust, 127, 1),
      (⟨2, 0, 1⟩, .torch .floor, 15, 1),
      (⟨0, 1, 1⟩, .solid, 204, 0),
      (⟨1, 1, 1⟩, .torch .floor, 85, 1),
      (⟨0, 2, 1⟩, .switch (.wall .south), 204, 0) ]
  cases := 8

theorem and3_12_certified : and3_12.Certified [(⟨0, 0, 0⟩, 128), (⟨0, 1, 0⟩, 170), (⟨2, 1, 0⟩, 240), (⟨0, 2, 1⟩, 204)] 12 :=
  and3_12.certified_of_check (by decide)

def mux17 : Wit where
  rows :=
    [ (⟨0, 0, 0⟩, .solid, 202, 2),
      (⟨0, 0, 1⟩, .dust, 202, 2),
      (⟨1, 0, 1⟩, .torch (.wall .east), 10, 2),
      (⟨2, 0, 1⟩, .solid, 245, 1),
      (⟨0, 1, 1⟩, .torch (.wall .north), 192, 2),
      (⟨0, 2, 1⟩, .solid, 63, 1),
      (⟨0, 3, 1⟩, .solid, 204, 0),
      (⟨1, 3, 1⟩, .switch (.wall .west), 204, 0),
      (⟨1, 0, 2⟩, .torch (.wall .north), 85, 1),
      (⟨2, 0, 2⟩, .dust, 245, 1),
      (⟨1, 1, 2⟩, .solid, 170, 0),
      (⟨2, 1, 2⟩, .switch (.wall .north), 240, 0),
      (⟨0, 2, 2⟩, .dust, 63, 1),
      (⟨1, 2, 2⟩, .torch (.wall .east), 15, 1),
      (⟨2, 2, 2⟩, .solid, 240, 0),
      (⟨0, 3, 2⟩, .torch .floor, 51, 1),
      (⟨1, 1, 3⟩, .switch .floor, 170, 0) ]
  cases := 8

theorem mux17_certified : mux17.Certified [(⟨0, 0, 1⟩, 202), (⟨1, 3, 1⟩, 204), (⟨2, 1, 2⟩, 240), (⟨1, 1, 3⟩, 170)] 17 :=
  mux17.certified_of_check (by decide)

def muxD18 : Wit where
  rows :=
    [ (⟨1, 0, 0⟩, .torch (.wall .north), 85, 1),
      (⟨1, 1, 0⟩, .solid, 170, 0),
      (⟨2, 1, 0⟩, .switch (.wall .west), 170, 0),
      (⟨0, 0, 1⟩, .torch (.wall .east), 10, 2),
      (⟨1, 0, 1⟩, .solid, 245, 1),
      (⟨1, 1, 1⟩, .repeater .north, 240, 1),
      (⟨2, 1, 1⟩, .torch (.wall .north), 15, 1),
      (⟨1, 2, 1⟩, .switch (.wall .east), 240, 0),
      (⟨2, 2, 1⟩, .solid, 240, 0),
      (⟨1, 3, 1⟩, .switch (.wall .east), 204, 0),
      (⟨2, 3, 1⟩, .solid, 204, 0),
      (⟨0, 0, 2⟩, .solid, 202, 4),
      (⟨1, 0, 2⟩, .repeater .east, 192, 4),
      (⟨2, 0, 2⟩, .torch (.wall .north), 192, 3),
      (⟨2, 1, 2⟩, .solid, 63, 2),
      (⟨2, 2, 2⟩, .repeater .north, 51, 2),
      (⟨2, 3, 2⟩, .torch .floor, 51, 1),
      (⟨0, 0, 3⟩, .dust, 202, 4) ]
  cases := 8

theorem muxD18_certified : muxD18.Certified [(⟨0, 0, 3⟩, 202), (⟨2, 1, 0⟩, 170), (⟨1, 2, 1⟩, 240), (⟨1, 3, 1⟩, 204)] 18 :=
  muxD18.certified_of_check (by decide)

def xorAuto14 : Wit where
  rows :=
    [ (⟨0, 0, 0⟩, .solid, 6, 2),
      (⟨0, 0, 1⟩, .dust, 6, 2),
      (⟨0, 1, 1⟩, .torch (.wall .north), 2, 2),
      (⟨0, 2, 1⟩, .solid, 13, 1),
      (⟨0, 0, 2⟩, .torch (.wall .east), 4, 2),
      (⟨1, 0, 2⟩, .solid, 11, 1),
      (⟨1, 1, 2⟩, .solid, 10, 0),
      (⟨0, 2, 2⟩, .dust, 13, 1),
      (⟨1, 2, 2⟩, .torch (.wall .south), 5, 1),
      (⟨0, 0, 3⟩, .torch (.wall .north), 3, 1),
      (⟨1, 0, 3⟩, .dust, 11, 1),
      (⟨0, 1, 3⟩, .solid, 12, 0),
      (⟨1, 1, 3⟩, .switch .floor, 10, 0),
      (⟨0, 2, 3⟩, .switch (.wall .south), 12, 0) ]
  cases := 4

theorem xorAuto14_certified : xorAuto14.Certified [(⟨0, 0, 1⟩, 6), (⟨1, 1, 3⟩, 10), (⟨0, 2, 3⟩, 12)] 14 :=
  xorAuto14.certified_of_check (by decide)


/-! ## Witnesses with dust wires (track W2)

`Wit` reads every lit dust at level 15, so a dust that is lit only through another dust
(a wire or a stair) does not fit it. `WitL` adds a level table `lv`: a listed dust has
level `lv[q]` in a case `q` where its class bit is set (unlisted dust and unlisted cases:
15), and 0 elsewhere. The check adds `lvCheck` (every listed level in `1..15`); the rest
is `Wit.check` on the same rows, and `WitL.certified_of_check` gives the same
`Certified` conclusions for the state with these levels. -/

/-- A witness layout with a dust level table. -/
structure WitL where
  rows : List (Pos × Block × Nat × Nat)
  cases : Nat
  lv : List (Pos × List Nat)

namespace WitL

variable (W : WitL)

/-- The rows as a `Wit` (same world, classes and stages). -/
def toWit : Wit := ⟨W.rows, W.cases⟩

def w : World := W.toWit.w

def cells : List Pos := W.toWit.cells

def stage (p : Pos) : Nat := W.toWit.stage p

/-- The listed level of a lit dust (15 when unlisted). -/
def lvl (q : Nat) (p : Pos) : Nat :=
  match W.lv.find? (·.1 == p) with
  | some r => r.2.getD (q % W.cases) 15
  | none => 15

def st (q : Nat) : State where
  lit p := W.toWit.on q p
  level p := if W.toWit.on q p then W.lvl q p else 0

def inp (q : Nat) : Pos → Bool := (W.st q).lit

def settledCheck : Bool :=
  (List.range W.cases).all fun q => settledOn W.w (W.st q) (W.inp q) W.cells

def lvCheck : Bool := W.lv.all fun r => r.2.all fun l => decide (0 < l) && decide (l ≤ 15)

def shows (p : Pos) (m : Nat) : Bool :=
  (List.range W.cases).all fun q => physPw W.w (W.st q) p == m.testBit q

def check (shown : List (Pos × Nat)) (n : Nat) : Bool :=
  decide (0 < W.cases) && supportCheck W.w W.cells && W.settledCheck &&
    gateAcyclicCheck W.w W.cells W.stage && W.toWit.stageCheck && W.toWit.wireFedCheck &&
    W.toWit.noDecayCheck && W.lvCheck && shown.all (fun o => W.shows o.1 o.2) &&
    decide (Domain.blocks W.w W.cells = n)

/-- `Wit.Certified` for the state with the listed levels. -/
structure Certified (shown : List (Pos × Nat)) (n : Nat) : Prop where
  support : Support W.w
  settled : ∀ q, Settled W.w (W.st q) (W.inp q)
  gateAcyclic : GateAcyclic W.w W.stage
  shows : ∀ o ∈ shown, ∀ q, q < W.cases → physPw W.w (W.st q) o.1 = o.2.testBit q
  blocks : Domain.blocks W.w W.cells = n
  mergedPhi :
    EagerPhi Mode.mergedDust witCfg (kindsOf W.w) (torchesOf W.w)
        (toElectrical W.w (fun q => physPw W.w (W.st q))) (physJ W.w W.stage) ∧
      DustCovered W.w (fun q => physPw W.w (W.st q)) ∧
      ∀ q, Founded (strongGraph (toElectrical W.w (fun q => physPw W.w (W.st q)))
        (kindsOf W.w) (torchesOf W.w))
        ((toElectrical W.w (fun q => physPw W.w (W.st q))).powered q)

theorem fin : FiniteWorld W.w W.cells := W.toWit.fin

theorem lvl_mod (q : Nat) (p : Pos) : W.lvl (q % W.cases) p = W.lvl q p := by
  simp [lvl]

theorem st_mod (q : Nat) : W.st (q % W.cases) = W.st q := by
  have h : ∀ p, W.toWit.on (q % W.cases) p = W.toWit.on q p := fun p => W.toWit.on_mod q p
  simp only [st, lvl_mod, h]

theorem lvl_bounds (h : W.lvCheck = true) (q : Nat) (p : Pos) : 0 < W.lvl q p ∧ W.lvl q p ≤ 15 := by
  unfold lvl
  split
  · rename_i r hr
    have hall := List.all_eq_true.1 h r (List.mem_of_find?_eq_some hr)
    rw [List.getD_eq_getElem?_getD]
    cases hx : r.2[q % W.cases]? with
    | none => simp
    | some x =>
      have := List.all_eq_true.1 hall x (List.mem_of_getElem? hx)
      simp only [Bool.and_eq_true, decide_eq_true_eq] at this
      simpa using this
  · exact ⟨by decide, Nat.le_refl _⟩

theorem settled_of (hc : 0 < W.cases) (h : W.settledCheck = true) :
    ∀ q, Settled W.w (W.st q) (W.inp q) := by
  intro q
  have hq : q % W.cases ∈ List.range W.cases := List.mem_range.2 (Nat.mod_lt _ hc)
  have := List.all_eq_true.1 h _ hq
  simp only [inp, W.st_mod] at this
  exact settled_of_settledOn W.fin this

theorem noDecay_of (hS : Support W.w) (hl : W.lvCheck = true) (h : W.toWit.noDecayCheck = true)
    (q : Nat) : NoDecay W.w (W.st q) := by
  intro s t hf hs
  obtain ⟨hsm, htm⟩ := feeds_mem W.fin hS hf
  have := List.all_eq_true.1 (List.all_eq_true.1 h s hsm) t htm
  have hf' : feeds W.toWit.w s t .dust .dust = true := hf
  simp only [hf', Bool.not_true, Bool.false_or, beq_iff_eq] at this
  have hon : W.toWit.on q s = W.toWit.on q t := by simp [Wit.on, this]
  simp only [st] at hs ⊢
  rw [← hon]
  split at hs
  · rename_i hon'
    simp only [hon', ↓reduceIte]
    exact (W.lvl_bounds hl q t).1
  · omega

theorem level_le (hl : W.lvCheck = true) (q : Nat) (p : Pos) : (W.st q).level p ≤ 15 := by
  simp only [st]
  split
  · exact (W.lvl_bounds hl q p).2
  · omega

theorem certified_of_check {shown : List (Pos × Nat)} {n : Nat} (h : W.check shown n = true) :
    W.Certified shown n := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hc, hsup⟩, hset⟩, hga⟩, hsl⟩, hwf⟩, hnd⟩, hlv⟩, hsh⟩, hn⟩ := h
  have hS := support_of_check W.fin hsup
  have hacyc := gateAcyclic_of_check W.fin hS hga
  refine ⟨hS, W.settled_of hc hset, hacyc, ?_, hn, ?_⟩
  · intro o ho q hq
    have := List.all_eq_true.1 (List.all_eq_true.1 hsh o ho) q (List.mem_range.2 hq)
    simpa using this
  · exact physical_merged hS hacyc rfl (W.toWit.stage_le hsl) (W.toWit.wireFed_of hwf)
      (W.settled_of hc hset) (W.noDecay_of hS hlv hnd) (W.level_le hlv)

end WitL


/-! ### A dust wire

An inverter whose output dust `(0, 3, 1)` is lit only through the dust `(0, 2, 1)` beside
the torch: level 14 in case 0 (lever off). `WitL` certifies it; read with every lit dust at
15 (`Wit`), the same rows fail the check (`wireInv_needs_levels`). The Rust twin is
`survivor_embed::tests::wire_inverter_levels`. -/

def wireInvRows : List (Pos × Block × Nat × Nat) :=
  [ (⟨0, 0, 1⟩, .solid, 2, 0), (⟨0, 0, 2⟩, .switch .floor, 2, 0),
    (⟨0, 1, 1⟩, .torch (.wall .south), 1, 1), (⟨0, 2, 0⟩, .solid, 1, 1), (⟨0, 2, 1⟩, .dust, 1, 1),
    (⟨0, 3, 0⟩, .solid, 1, 1), (⟨0, 3, 1⟩, .dust, 1, 1) ]

def wireInv : WitL where
  rows := wireInvRows
  cases := 2
  lv := [(⟨0, 3, 1⟩, [14, 15])]

theorem wireInv_certified : wireInv.Certified [(⟨0, 3, 1⟩, 1), (⟨0, 0, 2⟩, 2)] 7 :=
  wireInv.certified_of_check (by decide)

theorem wireInv_needs_levels : (Wit.mk wireInvRows 2).check [(⟨0, 3, 1⟩, 1), (⟨0, 0, 2⟩, 2)] 7 = false := by
  decide

/-! ### Half adder, merged mode, 18 blocks (track W2)

Found by the embedder on a heuristic node set (merged XOR2 survivor 0 at budget 14 plus
`T(0x8) S(0x7,0x0) D(0x7)`, budget 19, sum output placed first); it uses the torch class
`0x5` twice. Outputs: sum dust `(1, 0, 1)` (`0x6`), carry torch `(1, 2, 2)` (`0x8`);
levers `a` at `(1, 0, 3)`, `b` at `(1, 1, 2)`. Every lit dust is at 15, so `Wit` suffices. -/

def haM18 : Wit where
  rows :=
    [ (⟨1, 0, 0⟩, .solid, 6, 2),
      (⟨1, 0, 1⟩, .dust, 6, 2),
      (⟨2, 0, 1⟩, .torch (.wall .north), 2, 2),
      (⟨2, 1, 1⟩, .solid, 13, 1),
      (⟨0, 0, 2⟩, .solid, 11, 1),
      (⟨1, 0, 2⟩, .torch (.wall .west), 4, 2),
      (⟨0, 1, 2⟩, .solid, 12, 0),
      (⟨1, 1, 2⟩, .switch (.wall .west), 12, 0),
      (⟨2, 1, 2⟩, .dust, 13, 1),
      (⟨0, 2, 2⟩, .solid, 7, 1),
      (⟨1, 2, 2⟩, .torch (.wall .west), 8, 2),
      (⟨0, 0, 3⟩, .dust, 11, 1),
      (⟨1, 0, 3⟩, .switch (.wall .north), 10, 0),
      (⟨0, 1, 3⟩, .torch .floor, 3, 1),
      (⟨1, 1, 3⟩, .solid, 10, 0),
      (⟨2, 1, 3⟩, .torch (.wall .west), 5, 1),
      (⟨0, 2, 3⟩, .dust, 7, 1),
      (⟨1, 2, 3⟩, .torch (.wall .south), 5, 1) ]
  cases := 4

theorem haM18_certified :
    haM18.Certified [(⟨1, 0, 1⟩, 6), (⟨1, 2, 2⟩, 8), (⟨1, 0, 3⟩, 10), (⟨1, 1, 2⟩, 12)] 18 :=
  haM18.certified_of_check (by decide)

end RedstoneFormal.Domain.SurvivorWitness
