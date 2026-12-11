import RedstoneFormal.Spec
import RedstoneFormal.Domain.SurvivorWitnessPhi

/-!
# Which witnesses are `Spec` members (`docs/spec_relations.md` 3절)

`specWitOk P I b cells σ` is `TreeLibrary.witOk` with the bit map `σ` given (lever `L[i]`
reads bit `σ[i]`, `L` the switches in box order) and three more checks: distinct levers read
distinct bits, levers on `P.lever` cells, and each output is found on a `P.out` cell.
`specWitOk_sound` turns it into `Spec P I (witWorld I.box cells)` with `b` blocks.

Results (all kernel `decide`, no `native_decide`):

| witness | instance, box | `Spec phiPins` | `Spec facePins` | `Spec anyPins` |
|---|---|---|---|---|
| `nand8` | NAND2, 2x4x3 | **yes** (8) | yes | yes |
| `inverter132` | NOT, 1x3x2 | yes (3) | yes | yes |
| `xorAuto14` | XOR2, 2x6x4 | **yes** (14) | yes | yes |
| `xor14` (= `TightM.Witness` / `mx_merged_phi`) | XOR2, 2x6x4 | yes (14) | yes | yes |
| `xnor15` | XNOR2, 2x6x4 | yes (15) | yes | yes |
| `and3_12` | AND3, 3x6x4 | yes (12) | — | yes |
| `muxD18b` | MUX, 3x6x4 | yes (18) | — | yes |
| `mux17` | MUX, 3x6x4 | **no** (interior levers) | no | **yes** (17) |
| `haM18` | half adder, 3x6x4 | **no** (interior lever) | no | **yes** (18) |

(`—`: not checked.) `mux17` and `haM18` are physical layouts with an interior lever, so they
witness the `anyPins` optimum only.
-/

namespace RedstoneFormal.Spec

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Core RedstoneFormal.Search.Lib
open RedstoneFormal.Search.LibPhi RedstoneFormal.Domain.SurvivorWitness

/-! ## The check -/

/-- `witOk` with a given bit map `σ`, distinct bits, and the pin rule `P`. -/
def specWitOk (P : PinRule) (I : Instance) (b : Nat) (cells : List (Pos × Nat)) (σ : List Nat) : Bool :=
  let w := witWorld I.box cells
  let nz := nonAir I.box w
  let L := switches I.box w
  supportCheck w nz && gateAcyclicCheck w nz (stageOf w nz) &&
    blocks w I.box.cells == b && L.length == I.n &&
    L.all (fun p => P.lever I.box p) &&
    L.all (fun p => decide (lk L σ 0 p < I.n)) &&
    L.all (fun p => L.all fun q => p == q || lk L σ 0 p != lk L σ 0 q) &&
    I.outs.all fun f => nz.any fun o => P.out I.box o && goodOut I w (encOf L σ) f o

theorem mem_switches {bx : Box} {cells : List (Pos × Nat)} {p : Pos} {a : Attach}
    (ht : witWorld bx cells p = .switch a) : p ∈ switches bx (witWorld bx cells) := by
  have hc : bx.contains p = true := by
    cases hc : bx.contains p
    · rw [witWorld_out hc] at ht; cases ht
    · rfl
  exact List.mem_filter.2 ⟨Box.mem_cells_of_contains hc, by rw [ht]; rfl⟩

/-- **A checked witness is a `Spec P` member with `b` blocks.** -/
theorem specWitOk_sound {P : PinRule} {I : Instance} {b : Nat} {cells : List (Pos × Nat)}
    {σ : List Nat} (hp : Periodic I) (h : specWitOk P I b cells σ = true) :
    Spec P I (witWorld I.box cells) ∧ blocks (witWorld I.box cells) I.box.cells = b := by
  simp only [specWitOk, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨hsup, hacyc⟩, hb⟩, hlen⟩, hpin⟩, hlev⟩, hdist⟩, hout⟩ := h
  have hfin : FiniteWorld (witWorld I.box cells) I.box.cells := witWorld_fin _ _
  have hfnz := nonAir_fin hfin
  have hS : Support (witWorld I.box cells) := support_of_check hfnz hsup
  have hga := gateAcyclic_of_check hfnz hS hacyc
  have hst : ∀ input, Staged (witWorld I.box cells) input
      (stageOf (witWorld I.box cells) (nonAir I.box (witWorld I.box cells))) :=
    staged_of_gateAcyclic hS hfnz hga
  refine ⟨⟨fun p hp => witWorld_out hp, hS, ⟨_, hga⟩, fun p a ht => hpin p (mem_switches ht),
    switches I.box (witWorld I.box cells), encOf (switches I.box (witWorld I.box cells)) σ,
    I.outs.map (fun f => (((nonAir I.box (witWorld I.box cells)).find? (fun o => P.out I.box o &&
      goodOut I (witWorld I.box cells) (encOf (switches I.box (witWorld I.box cells)) σ) f o)).getD
        ⟨0, 0, 0⟩, f)),
    LeverList.mk (fun p a ht => mem_switches ht) (fun p hp => ?_), (Box.cells_nodup _).filter _, hlen,
    fun p hp => ⟨_, hlev p hp, fun _ => rfl⟩, ?_, fun x => settled_exists hfin (hst _), ?_, ?_⟩, hb⟩
  · have hs := (List.mem_filter.1 hp).2
    cases hw : witWorld I.box cells p with
    | switch a => exact ⟨a, rfl⟩
    | _ => rw [hw] at hs; cases hs
  · refine leverInj_of_bits (lk (switches I.box (witWorld I.box cells)) σ 0) hlev
      (fun _ _ _ => rfl) (fun p hp q hq he => ?_)
    have := hdist p hp q hq
    simp only [Bool.or_eq_true, beq_iff_eq, bne_iff_ne, ne_eq] at this
    rcases this with h | h
    · exact h
    · exact absurd he h
  · simp [List.map_map, Function.comp_def]
  · intro of hof
    simp only [List.mem_map] at hof
    obtain ⟨f, hf, rfl⟩ := hof
    have hg := find_good (⟨0, 0, 0⟩ : Pos) (List.any_eq_true.1 (hout f hf))
    generalize ((nonAir I.box (witWorld I.box cells)).find? (fun o => P.out I.box o &&
      goodOut I (witWorld I.box cells) (encOf (switches I.box (witWorld I.box cells)) σ) f o)).getD
        ⟨0, 0, 0⟩ = o at hg ⊢
    simp only [Bool.and_eq_true] at hg
    obtain ⟨hpo, hgo⟩ := hg
    simp only [goodOut, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq] at hgo
    obtain ⟨hob, hall⟩ := hgo
    refine ⟨outCell_of_outB hob, hpo, fun x => ⟨settled_exists hfin (hst _), fun s hs => ?_⟩⟩
    have hx : x % 2 ^ I.n < 2 ^ I.n := Nat.mod_lt _ (Nat.two_pow_pos _)
    obtain ⟨hset, hobs⟩ := hall _ hx
    have hs0 := settled_of_settledOn hfin hset
    have hs' : Settled (witWorld I.box cells) s
        (encOf (switches I.box (witWorld I.box cells)) σ (x % 2 ^ I.n)) := by
      refine settled_congr_input (fun p a ht => ?_) hs
      simp [encOf, Nat.testBit_mod_two_pow, hlev p (mem_switches ht)]
    obtain ⟨hga', hda⟩ := settled_unique hfin (hst _) hs' hs0
    rw [obsAt_eq hob hga' hda, hobs, ← hp f hf x]

/-! ## The witnesses as cell lists -/

/-- The rows of a survivor witness as `TreeLibrary` cells (kind codes `kindIdx`). -/
def witCells (W : Wit) : List (Pos × Nat) := W.rows.map fun r => (r.1, kindIdx r.2.1)

def box243 : Box := ⟨2, 4, 3⟩
def box264 : Box := ⟨2, 6, 4⟩
def box364 : Box := ⟨3, 6, 4⟩

/-! ### NAND2 2x4x3: the 8-block NAND -/

theorem nand8_specWit : specWitOk phiPins (ttInst nand8Box 2 [7]) 8 nand8Cells [0, 1] = true := by
  decide +kernel

/-- **The 8-block NAND is a `Spec` member** (levers on the boundary of the 2x4x3 box). -/
theorem nand8_spec :
    Spec phiPins (ttInst nand8Box 2 [7]) nand8World ∧ blocks nand8World nand8Box.cells = 8 :=
  specWitOk_sound (ttInst_periodic _ _ _) nand8_specWit

theorem nand8_spec_face : specWitOk facePins (ttInst nand8Box 2 [7]) 8 nand8Cells [0, 1] = true := by
  decide +kernel

/-- **NAND2 in 2x4x3: the `Spec` optimum is 8** (every pin rule between `phiPins` and
`anyPins`): the static bound `blockBoundSupp = 8` (`nand8_entry`'s `bound` leaf) and the
8-block NAND. -/
theorem nand8_specOpt : SpecOpt phiPins (ttInst nand8Box 2 [7]) 8 := by
  have he := nand8_entry
  simp only [treeEntryOk2, Bool.and_eq_true] at he
  exact specOpt_of (spec_none_of_noLayout (checkS2_sound he.1)) nand8_spec.1 nand8_spec.2

theorem nand8_specOpt_any : SpecOpt anyPins (ttInst nand8Box 2 [7]) 8 := by
  have he := nand8_entry
  simp only [treeEntryOk2, Bool.and_eq_true] at he
  exact specOpt_of (spec_none_of_noLayout (checkS2_sound he.1))
    (nand8_spec.1.mono (le_anyPins _)) nand8_spec.2

/-! ### NOT 1x3x2 -/

theorem inverter132_specWit : specWitOk phiPins (ttInst ⟨1, 3, 2⟩ 1 [1]) 3 inverter132Cells [0] = true := by
  decide +kernel

/-- **The inverter's `Spec` optimum is 3** (library tree entry + witness). -/
theorem inverter132_specOpt : SpecOpt phiPins (ttInst ⟨1, 3, 2⟩ 1 [1]) 3 := by
  have he := inverter132_entry
  simp only [treeEntryOk2, Bool.and_eq_true] at he
  have hw := specWitOk_sound (ttInst_periodic _ _ _) inverter132_specWit
  exact specOpt_of (spec_none_of_noLayout (checkS2_sound he.1)) hw.1 hw.2

/-! ### XOR2 / XNOR2 2x6x4 -/

theorem xorAuto14_specWit : specWitOk phiPins (ttInst box264 2 [6]) 14 (witCells xorAuto14) [1, 0] = true := by
  decide +kernel

/-- **The 14-block XOR2 is a `Spec` member** of 2x6x4. -/
theorem xorAuto14_spec :
    Spec phiPins (ttInst box264 2 [6]) (witWorld box264 (witCells xorAuto14)) ∧
      blocks (witWorld box264 (witCells xorAuto14)) box264.cells = 14 :=
  specWitOk_sound (ttInst_periodic _ _ _) xorAuto14_specWit

theorem xorAuto14_specWit_face :
    specWitOk facePins (ttInst box264 2 [6]) 14 (witCells xorAuto14) [1, 0] = true := by
  decide +kernel

/-- The rows and the cell list describe the same world on the box. -/
theorem xorAuto14_same :
    box264.cells.all (fun p => xorAuto14.w p == witWorld box264 (witCells xorAuto14) p) = true := by
  decide +kernel

theorem xor14_specWit : specWitOk phiPins (ttInst box264 2 [6]) 14 (witCells xor14) [1, 0] = true := by
  decide +kernel

theorem xor14_spec :
    Spec phiPins (ttInst box264 2 [6]) (witWorld box264 (witCells xor14)) ∧
      blocks (witWorld box264 (witCells xor14)) box264.cells = 14 :=
  specWitOk_sound (ttInst_periodic _ _ _) xor14_specWit

theorem xnor15_specWit : specWitOk phiPins (ttInst box264 2 [9]) 15 (witCells xnor15) [0, 1] = true := by
  decide +kernel

theorem xnor15_spec :
    Spec phiPins (ttInst box264 2 [9]) (witWorld box264 (witCells xnor15)) ∧
      blocks (witWorld box264 (witCells xnor15)) box264.cells = 15 :=
  specWitOk_sound (ttInst_periodic _ _ _) xnor15_specWit

/-! ### 3x6x4: AND3, MUX, half adder -/

theorem and3_12_specWit : specWitOk phiPins (ttInst box364 3 [128]) 12 (witCells and3_12) [0, 1, 2] = true := by
  decide +kernel

theorem and3_12_spec :
    Spec phiPins (ttInst box364 3 [128]) (witWorld box364 (witCells and3_12)) ∧
      blocks (witWorld box364 (witCells and3_12)) box364.cells = 12 :=
  specWitOk_sound (ttInst_periodic _ _ _) and3_12_specWit

theorem muxD18b_specWit :
    specWitOk phiPins (ttInst box364 3 [202]) 18 SurvivorWitnessPhi.muxD18bCells [0, 2, 1] = true := by
  decide +kernel

/-- **The 18-block default MUX is a `Spec` member** of 3x6x4. -/
theorem muxD18b_spec :
    Spec phiPins (ttInst box364 3 [202]) (witWorld box364 SurvivorWitnessPhi.muxD18bCells) ∧
      blocks (witWorld box364 SurvivorWitnessPhi.muxD18bCells) box364.cells = 18 :=
  specWitOk_sound (ttInst_periodic _ _ _) muxD18b_specWit

theorem mux17_specWit_any : specWitOk anyPins (ttInst box364 3 [202]) 17 (witCells mux17) [0, 1, 2] = true := by
  decide +kernel

/-- **The 17-block MUX is an `anyPins` member** (physical, no pin condition). -/
theorem mux17_spec_any :
    Spec anyPins (ttInst box364 3 [202]) (witWorld box364 (witCells mux17)) ∧
      blocks (witWorld box364 (witCells mux17)) box364.cells = 17 :=
  specWitOk_sound (ttInst_periodic _ _ _) mux17_specWit_any

/-- **… but no `Spec phiPins` member**: the lever at `(1, 3, 1)` is interior. -/
theorem mux17_not_spec : ¬ Spec phiPins (ttInst box364 3 [202]) (witWorld box364 (witCells mux17)) :=
  not_spec_of_interior_lever (p := ⟨1, 3, 1⟩) (a := .wall .west) (by decide +kernel) (by decide)

theorem haM18_specWit_any : specWitOk anyPins (ttInst box364 2 [6, 8]) 18 (witCells haM18) [0, 1] = true := by
  decide +kernel

/-- **The 18-block merged half adder is an `anyPins` member.** -/
theorem haM18_spec_any :
    Spec anyPins (ttInst box364 2 [6, 8]) (witWorld box364 (witCells haM18)) ∧
      blocks (witWorld box364 (witCells haM18)) box364.cells = 18 :=
  specWitOk_sound (ttInst_periodic _ _ _) haM18_specWit_any

/-- **… but no `Spec phiPins` member**: the lever at `(1, 1, 2)` is interior. -/
theorem haM18_not_spec : ¬ Spec phiPins (ttInst box364 2 [6, 8]) (witWorld box364 (witCells haM18)) :=
  not_spec_of_interior_lever (p := ⟨1, 1, 2⟩) (a := .wall .west) (by decide +kernel) (by decide)

end RedstoneFormal.Spec
