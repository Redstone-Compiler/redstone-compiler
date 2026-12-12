import RedstoneFormal.SpecWitness
import RedstoneFormal.SpecNetwork
import RedstoneFormal.SearchCheckFastS5

/-!
# `Spec` intervals of the benchmark instances (`docs/spec_relations.md` 3절)

Lower bounds use `Spec`-level theorems only (`spec_static_bound`, `spec_none_of_noLayout`);
upper bounds use witnesses proved to be `Spec` members (`SpecWitness.lean`). Every lower
bound holds for every pin rule (it is proved through `Spec.realizes`).

| instance | box | `Spec phiPins` (Lean) | `Spec anyPins` (Lean) | merged Φ upper (Lean) |
|---|---|---|---|---|
| NOT | 1x3x2 | **= 3** | = 3 | 3 |
| NAND2 | 2x4x3 | **= 8** | = 8 | 8 (`= 8`) |
| XOR2 | 2x6x4 | [9, 14] | [9, 14] | 14 (`xor14_phiAdm_merged`) |
| XNOR2 | 2x6x4 | [11, 15] | [11, 15] | — (`xnor15` breaks a Φ ban) |
| MUX | 3x6x4 | [10, 14] | [10, 14] | 14 (`mux14_phiAdm_merged`) |
| half adder | 3x6x4 | [11, 15] | [11, 15] | — |
| AND3 | 3x6x4 | [—, 12] | [—, 12] | — (`and3_12` breaks a Φ ban) |

**MUX and the netlist vocabulary.** The 14-block MUX (`mux14_spec`, `mux14_phiAdm_merged`)
was found by the anytime driver; earlier the table read [10, 18] / [10, 17] / 18. The figures
"merged MUX ≥ 17" (`phi_interference_bound_merged`) and "default MUX = 18" are optima relative
to the netlist vocabulary (`hvoc` / `VocabCore`): the 14-block layout's merged dust carries
signals outside it.

**NAND2 against Φ.** The `Spec` optimum 8 equals the merged-Φ optimum (`nand8_phiOpt_merged`)
and lies strictly below the default-Φ optimum 9 (`nand9_phiOpt_default`, given the compiled
`search-check-fast` run). The 8-block NAND is a `Spec` member and no default-Φ solution
(`nand_default_phi_strict`), so default Φ ⊊ `Spec` on this instance.
-/

namespace RedstoneFormal.Spec

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Lib RedstoneFormal.Search.LibPhi
open RedstoneFormal.Domain.SurvivorWitness

/-! ## Static lower bounds (kernel values of `blockBoundSupp`) -/

theorem bound_xor2 : blockBoundSupp 2 (outMasks (ttInst box264 2 [6])) 6 = 9 := by decide +kernel
theorem bound_xnor2 : blockBoundSupp 2 (outMasks (ttInst box264 2 [9])) 6 = 11 := by decide +kernel
theorem bound_ha : blockBoundSupp 2 (outMasks (ttInst box364 2 [6, 8])) 5 = 11 := by decide +kernel
theorem bound_mux : blockBoundSupp 3 (outMasks (ttInst box364 3 [202])) 2 = 10 := by decide +kernel

/-- **XOR2 2x6x4: every `Spec` member has at least 9 blocks** (any pin rule). -/
theorem xor2_spec_lower {P : PinRule} {w : World} (h : Spec P (ttInst box264 2 [6]) w) :
    9 ≤ blocks w box264.cells := by
  have := spec_static_bound h (by decide) 6
  exact Nat.le_trans (Nat.le_of_eq bound_xor2.symm) this

theorem xnor2_spec_lower {P : PinRule} {w : World} (h : Spec P (ttInst box264 2 [9]) w) :
    11 ≤ blocks w box264.cells := by
  have := spec_static_bound h (by decide) 6
  exact Nat.le_trans (Nat.le_of_eq bound_xnor2.symm) this

theorem ha_spec_lower {P : PinRule} {w : World} (h : Spec P (ttInst box364 2 [6, 8]) w) :
    11 ≤ blocks w box364.cells := by
  have := spec_static_bound h (by decide) 5
  exact Nat.le_trans (Nat.le_of_eq bound_ha.symm) this

/-- MUX 3x6x4 (fuel 2; fuel 6 would give the Rust value 12 but times out in the kernel). -/
theorem mux_spec_lower {P : PinRule} {w : World} (h : Spec P (ttInst box364 3 [202]) w) :
    10 ≤ blocks w box364.cells := by
  have := spec_static_bound h (by decide) 2
  exact Nat.le_trans (Nat.le_of_eq bound_mux.symm) this

/-! ## Intervals -/

/-- **XOR2 2x6x4: `Spec` ∈ [9, 14]** (`phiPins`). -/
theorem xor2_spec_interval :
    (∀ w, Spec phiPins (ttInst box264 2 [6]) w → 9 ≤ blocks w box264.cells) ∧
      ∃ w, Spec phiPins (ttInst box264 2 [6]) w ∧ blocks w box264.cells = 14 :=
  ⟨fun _ h => xor2_spec_lower h, _, xorAuto14_spec⟩

/-- **XNOR2 2x6x4: `Spec` ∈ [11, 15]** (`phiPins`). -/
theorem xnor2_spec_interval :
    (∀ w, Spec phiPins (ttInst box264 2 [9]) w → 11 ≤ blocks w box264.cells) ∧
      ∃ w, Spec phiPins (ttInst box264 2 [9]) w ∧ blocks w box264.cells = 15 :=
  ⟨fun _ h => xnor2_spec_lower h, _, xnor15_spec⟩

/-- **MUX 3x6x4: `Spec phiPins` ∈ [10, 18]**. -/
theorem mux_spec_interval :
    (∀ w, Spec phiPins (ttInst box364 3 [202]) w → 10 ≤ blocks w box364.cells) ∧
      ∃ w, Spec phiPins (ttInst box364 3 [202]) w ∧ blocks w box364.cells = 18 :=
  ⟨fun _ h => mux_spec_lower h, _, muxD18b_spec⟩

/-- **MUX 3x6x4: `Spec anyPins` ∈ [10, 17]** (the 17-block MUX has interior levers). -/
theorem mux_spec_any_interval :
    (∀ w, Spec anyPins (ttInst box364 3 [202]) w → 10 ≤ blocks w box364.cells) ∧
      ∃ w, Spec anyPins (ttInst box364 3 [202]) w ∧ blocks w box364.cells = 17 :=
  ⟨fun _ h => mux_spec_lower h, _, mux17_spec_any⟩

/-- Earlier 18-block half adder with an interior lever (`haM18_not_spec`).
The boundary-pin witness below improves the upper bound to 15. -/
theorem ha_spec_any_interval :
    (∀ w, Spec anyPins (ttInst box364 2 [6, 8]) w → 11 ≤ blocks w box364.cells) ∧
      ∃ w, Spec anyPins (ttInst box364 2 [6, 8]) w ∧ blocks w box364.cells = 18 :=
  ⟨fun _ h => ha_spec_lower h, _, haM18_spec_any⟩

/-- Native search witness for the half adder in 3x6x4, encoded by `kindIdx`.
The search reported carry then sum. We check the benchmark order (sum then carry)
directly, keeping the original lever bit map. -/
def ha15Cells : List (Pos × Nat) :=
  [(⟨0, 0, 0⟩, 4), (⟨0, 0, 1⟩, 7), (⟨0, 1, 1⟩, 1), (⟨0, 1, 2⟩, 2), (⟨0, 1, 3⟩, 4),
    (⟨0, 2, 2⟩, 4), (⟨1, 0, 0⟩, 1), (⟨1, 0, 1⟩, 2), (⟨1, 1, 3⟩, 1), (⟨1, 2, 2⟩, 1),
    (⟨2, 0, 1⟩, 7), (⟨2, 1, 1⟩, 1), (⟨2, 1, 2⟩, 2), (⟨2, 1, 3⟩, 14), (⟨2, 2, 2⟩, 14)]

theorem ha15_specWit :
    specWitOk phiPins (ttInst box364 2 [6, 8]) 15 ha15Cells [1, 0] = true := by
  decide +kernel

theorem ha15_spec :
    Spec phiPins (ttInst box364 2 [6, 8]) (witWorld box364 ha15Cells) ∧
      blocks (witWorld box364 ha15Cells) box364.cells = 15 :=
  specWitOk_sound (ttInst_periodic _ _ _) ha15_specWit

/-- **Half adder 3x6x4, `Spec phiPins` ∈ [11, 15].** -/
theorem ha_spec_interval15 :
    (∀ w, Spec phiPins (ttInst box364 2 [6, 8]) w → 11 ≤ blocks w box364.cells) ∧
      ∃ w, Spec phiPins (ttInst box364 2 [6, 8]) w ∧ blocks w box364.cells = 15 :=
  ⟨fun _ h => ha_spec_lower h, _, ha15_spec⟩

/-- **Half adder 3x6x4, `Spec anyPins` ∈ [11, 15].** -/
theorem ha_spec_any_interval15 :
    (∀ w, Spec anyPins (ttInst box364 2 [6, 8]) w → 11 ≤ blocks w box364.cells) ∧
      ∃ w, Spec anyPins (ttInst box364 2 [6, 8]) w ∧ blocks w box364.cells = 15 :=
  ⟨fun _ h => ha_spec_lower h, _, Spec.mono (le_anyPins _) ha15_spec.1, ha15_spec.2⟩

/-- AND3 3x6x4: a 12-block `Spec` member. -/
theorem and3_spec_upper : ∃ w, Spec phiPins (ttInst box364 3 [128]) w ∧ blocks w box364.cells = 12 :=
  ⟨_, and3_12_spec⟩

/-! ## NAND2 2x4x3 against Φ -/

/-- **Default Φ ⊊ `Spec` on NAND2 2x4x3**: the 8-block NAND is a `Spec` member and the
decoding of no default-Φ solution (any lever classes, flags and configuration). -/
theorem nand_default_phi_strict :
    Spec phiPins (ttInst nand8Box 2 [7]) nand8World ∧
      ∀ (cfg : OrderConfig) (fl : PhiMirror.Flags) (κ : Pos → Kind Nat), decode κ = nand8World →
        ¬ PhiAdm Mode.formula cfg fl nand8Box 2 [7] κ :=
  ⟨nand8_spec.1, fun _ _ _ hκ => nand8_not_default_phi hκ⟩

/-- **NAND2 2x4x3: `Spec` = merged Φ = 8 < default Φ = 9.** The default-Φ value rests on the
compiled `search-check-fast` run (`nand9_phiOpt_default`); the other two are kernel facts. -/
theorem nand_spec_vs_phi {bs : ByteArray} {offs : Array Nat} {root threads par : Nat}
    (hchk : Search.FastS5.checkFastS5 ⟨nand8Box, 2, [7].map (SearchTreeFormat.maskFn 2)⟩ 8 bs offs root
      threads par = true) (fl : PhiMirror.Flags) :
    SpecOpt phiPins (ttInst nand8Box 2 [7]) 8 ∧
      PhiOpt Mode.mergedDust cfgMerged fl nand8Box 2 [7] 8 ∧
      PhiOpt Mode.formula cfgDefault fl nand8Box 2 [7] 9 :=
  ⟨nand8_specOpt, nand8_phiOpt_merged fl, Search.FastS5.nand9_phiOpt_default hchk fl⟩

/-! ## Which witnesses are free-pin Φ solutions

`spec_of_phiAdm` makes every free-pin Φ solution a `Spec phiPins` member; the converse
fails. The survivor witnesses were certified as S0 layouts satisfying the *eager* merged
Φ (`Wit.Certified.mergedPhi`), which is not the free-pin Φ instance `PhiAdm`: that also
has the rsdsl bans, the box rules and the pin rules. -/

/-- **The hand-built XOR2 (`xor14`, the layout of `mx_merged_phi`) is a free-pin merged Φ
solution with 14 blocks** in 2x6x4. -/
theorem xor14_phiWit_merged :
    phiWitOkσ Mode.mergedDust cfgMerged box264 2 [6] 14 (witCells xor14) [1, 0] = true := by
  decide +kernel

theorem xor14_phiAdm_merged (fl : PhiMirror.Flags) :
    PhiAdm Mode.mergedDust cfgMerged fl box264 2 [6] (witKappa box264 (witCells xor14) [1, 0]) ∧
      phiBlocks box264 (witKappa box264 (witCells xor14) [1, 0]) = 14 :=
  phiWitOkσ_sound fl xor14_phiWit_merged

/-- **The 18-block default MUX is also a free-pin merged Φ solution.** -/
theorem muxD18b_phiWit_merged :
    phiWitOkσ Mode.mergedDust cfgMerged box364 3 [202] 18 SurvivorWitnessPhi.muxD18bCells [0, 2, 1] = true := by
  decide +kernel

theorem muxD18b_phiAdm_merged (fl : PhiMirror.Flags) :
    PhiAdm Mode.mergedDust cfgMerged fl box364 3 [202]
        (witKappa box364 SurvivorWitnessPhi.muxD18bCells [0, 2, 1]) ∧
      phiBlocks box364 (witKappa box364 SurvivorWitnessPhi.muxD18bCells [0, 2, 1]) = 18 :=
  phiWitOkσ_sound fl muxD18b_phiWit_merged

/-! ## The 14-block MUX (`docs/anytime_driver.md` 3.2)

Found by the anytime driver's LNS (Rust test `anytime_mux14_witness`). It uses merged-OR dust
whose signals (0xfa, 0xcf, 0x05, 0x30) are outside the netlist vocabulary of
`(a & ~s) | (b & s)`, so it is a merged-Φ solution of the free-pin instance but not one of
the vocabulary-restricted encodings behind the earlier "MUX ≥ 17 (merged)" and
"MUX = 18 (default)" figures: those are optima **relative to the netlist vocabulary**
(`hvoc` / `VocabCore`), not optima of Φ or `Spec`. -/

/-- The 14-block MUX 3x6x4 (kinds by `kindIdx`), lever bit map `[2, 0, 1]`. -/
def mux14Cells : List (Pos × Nat) :=
  [(⟨0, 0, 0⟩, 1), (⟨0, 0, 1⟩, 2), (⟨0, 1, 0⟩, 6), (⟨0, 1, 1⟩, 7), (⟨0, 1, 2⟩, 13), (⟨0, 2, 1⟩, 1),
    (⟨0, 2, 2⟩, 2), (⟨0, 3, 1⟩, 15), (⟨1, 0, 1⟩, 4), (⟨1, 0, 2⟩, 7), (⟨1, 1, 2⟩, 1), (⟨2, 0, 1⟩, 1),
    (⟨2, 0, 2⟩, 2), (⟨2, 1, 1⟩, 15)]

/-- The `Spec phiPins` witness check of the 14-block MUX (kernel). -/
theorem mux14_specWit :
    specWitOk phiPins (ttInst box364 3 [202]) 14 mux14Cells [2, 0, 1] = true := by
  decide +kernel

/-- The same check with 13 blocks fails: the layout has exactly 14 blocks. -/
theorem mux14_specWit_13 :
    specWitOk phiPins (ttInst box364 3 [202]) 13 mux14Cells [2, 0, 1] = false := by
  decide +kernel

/-- **A 14-block `Spec phiPins` MUX in 3x6x4.** -/
theorem mux14_spec :
    Spec phiPins (ttInst box364 3 [202]) (witWorld box364 mux14Cells) ∧
      blocks (witWorld box364 mux14Cells) box364.cells = 14 :=
  specWitOk_sound (ttInst_periodic _ _ _) mux14_specWit

/-- The free-pin merged-Φ witness check of the 14-block MUX (kernel). -/
theorem mux14_phiWit_merged :
    phiWitOkσ Mode.mergedDust cfgMerged box364 3 [202] 14 mux14Cells [2, 0, 1] = true := by
  decide +kernel

/-- **The 14-block MUX is a free-pin merged-Φ solution** (`PhiAdm`, every flag setting), so
the merged-Φ MUX optimum is at most 14. -/
theorem mux14_phiAdm_merged (fl : PhiMirror.Flags) :
    PhiAdm Mode.mergedDust cfgMerged fl box364 3 [202] (witKappa box364 mux14Cells [2, 0, 1]) ∧
      phiBlocks box364 (witKappa box364 mux14Cells [2, 0, 1]) = 14 :=
  phiWitOkσ_sound fl mux14_phiWit_merged

/-- **MUX 3x6x4: `Spec phiPins` ∈ [10, 14]** (supersedes the upper end of `mux_spec_interval`). -/
theorem mux_spec_interval14 :
    (∀ w, Spec phiPins (ttInst box364 3 [202]) w → 10 ≤ blocks w box364.cells) ∧
      ∃ w, Spec phiPins (ttInst box364 3 [202]) w ∧ blocks w box364.cells = 14 :=
  ⟨fun _ h => mux_spec_lower h, _, mux14_spec⟩

/-- **MUX 3x6x4: `Spec anyPins` ∈ [10, 14]** (the phiPins witness, by `Spec.mono`). -/
theorem mux_spec_any_interval14 :
    (∀ w, Spec anyPins (ttInst box364 3 [202]) w → 10 ≤ blocks w box364.cells) ∧
      ∃ w, Spec anyPins (ttInst box364 3 [202]) w ∧ blocks w box364.cells = 14 :=
  ⟨fun _ h => mux_spec_lower h, _, Spec.mono (le_anyPins _) mux14_spec.1, mux14_spec.2⟩

/-- **`xorAuto14`, `xnor15` and `and3_12` break the rsdsl switch-side ban** (`noSwitchSideCheck`:
the block beside a switch carries weak power that torches ignore but repeaters take, so the
rsdsl model forbids such placements), so they fail the free-pin Φ witness check in either
mode; they are `Spec` members but not certified Φ solutions. -/
theorem survivor_switchSide_fails :
    noSwitchSideCheck (witWorld box264 (witCells xorAuto14)) (nonAir box264 (witWorld box264 (witCells xorAuto14))) = false ∧
      noSwitchSideCheck (witWorld box264 (witCells xnor15)) (nonAir box264 (witWorld box264 (witCells xnor15))) = false ∧
      noSwitchSideCheck (witWorld box364 (witCells and3_12)) (nonAir box364 (witWorld box364 (witCells and3_12))) = false := by
  decide +kernel

/-- XOR2 2x6x4: the merged-Φ optimum is at most 14 (proved), every Φ optimum at least the
`Spec` bound 9. -/
theorem xor2_phi_merged_upper (fl : PhiMirror.Flags) :
    ∃ κ, PhiAdm Mode.mergedDust cfgMerged fl box264 2 [6] κ ∧ phiBlocks box264 κ = 14 :=
  ⟨_, xor14_phiAdm_merged fl⟩

theorem xor2_phi_lower {m : Mode} (hm : ModeOK m) {cfg : OrderConfig} {fl : PhiMirror.Flags}
    {κ : Pos → Kind Nat} (h : PhiAdm m cfg fl box264 2 [6] κ) : 9 ≤ phiBlocks box264 κ :=
  phi_lower_of_spec hm (fun _ hw => xor2_spec_lower hw) h

end RedstoneFormal.Spec
