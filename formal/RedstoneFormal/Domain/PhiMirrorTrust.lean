import RedstoneFormal.Domain.PhiMirror
import RedstoneFormal.XorSplit

/-!
# Track T3c: trust items of the Φ mirror closure

Recorded in `docs/mirror_yxy.md` section 7. Three items of the trust list 6.4 of
`Domain/PhiMirror.lean`.

**Split input sites (item 7).** N4 (`ExactTuning::split_input_sites`) and L0
(`XorSplit.lean`) split the budget-19 XOR2 refutation by the switch site of input `a`,
with the mirror rule left on inside every piece. `split_budget` shows this is sound with
**no invariance of the pieces**: the rule is applied to the full free instance (the
symmetry decision `dominance::free_instance` reads `input_sites`, not the split), so a
leader of the full instance has its lever in some group, and the group's restricted
instance with the same rule keeps it. The (y, z) groups are fixed by the x mirror but
swapped in pairs `(y, z) ↔ (L - 1 - y, z)` by the y and xy mirrors (`yzRestrict_map_x`,
`yzRestrict_map_y`, `yzRestrict_map_xy`, and the `decide` facts `xor_groups_x_fixed`,
`xor_groups_y_paired`, `xor_groups_y_moved`, `xor_groups_xy_paired`,
`xor_groups_xy_moved` on the `XorSplit` site lists), so the per-piece argument "each
piece is mirror invariant" would be **false**; the argument above does not need it.
`leaderClosed_free` discharges L0's `LeaderClosed` hypothesis relative to the Lean Φ.

**Search key (item 6).** `rustXs`/`rustYs` transcribe the bits the rsdsl rule
"대칭 제거: 상자를 뒤집은 배치 가운데 사전순으로 앞선 것만" compares (cells a mirror
moves, in the `mirror_tuples` order; filled or torch bits), `ChainHolds` its three clause
shapes over `Same[g, ·]`. `chainSat_iff_key` proves the clauses are satisfiable exactly
when `key κ ≤ key (g κ)` (binary value of the bits of all cells in that order), so the
Rust rule is an instance of `mirror_rule_preserving` (`rust_mirror_rule_preserving`).
-/

namespace RedstoneFormal.Domain.PhiMirrorTrust

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain
open RedstoneFormal.Domain.PhiMirror

variable {Class Case Out : Type} {m : Mode} {cfg : OrderConfig} {fl : Flags}

/-! ## Item 7: restricting one input's lever sites -/

/-- `split_input_sites`: the lever sites of class `k0` intersected with `G` (the other
classes keep theirs). -/
def restrict (P : Pins Class Case Out) (k0 : Class) (G : Pos → Attach → Prop) :
    Pins Class Case Out :=
  { P with inSite := fun c a k => P.inSite c a k ∧ (k = k0 → G c a) }

/-- A solution whose `k0` lever sits in `G` solves the restricted instance. -/
theorem phiSol_restrict {P : Pins Class Case Out} {κ : Pos → Kind Class}
    {pw : Case → Pos → Bool} {J : Justification Pos} (h : PhiSol m cfg fl P κ pw J)
    (k0 : Class) (G : Pos → Attach → Prop) (hG : ∀ c a, κ c = .switch a k0 → G c a) :
    PhiSol m cfg fl (restrict P k0 G) κ pw J where
  box := h.box
  repeaterBox := h.repeaterBox
  support := h.support
  noLock := h.noLock
  noSwitchSide := h.noSwitchSide
  eager := h.eager
  switch := h.switch
  site c a k hc := ⟨h.site c a k hc, fun hk => hG c a (hk ▸ hc)⟩
  inputs := h.inputs
  unique := h.unique
  output := h.output
  timing := h.timing
  lazy := h.lazy
  dustCovered := h.dustCovered

/-- A solution of the restricted instance solves the original one. -/
theorem phiSol_of_restrict {P : Pins Class Case Out} {κ : Pos → Kind Class}
    {pw : Case → Pos → Bool} {J : Justification Pos} {k0 : Class} {G : Pos → Attach → Prop}
    (h : PhiSol m cfg fl (restrict P k0 G) κ pw J) : PhiSol m cfg fl P κ pw J where
  box := h.box
  repeaterBox := h.repeaterBox
  support := h.support
  noLock := h.noLock
  noSwitchSide := h.noSwitchSide
  eager := h.eager
  switch := h.switch
  site c a k hc := (h.site c a k hc).1
  inputs := h.inputs
  unique := h.unique
  output := h.output
  timing := h.timing
  lazy := h.lazy
  dustCovered := h.dustCovered

/-- **The restricted Φ set is the Φ set cut by the site of the `k0` lever.** -/
theorem phiSet_restrict_iff (P : Pins Class Case Out) (k0 : Class) (G : Pos → Attach → Prop)
    (κ : Pos → Kind Class) :
    PhiSet m cfg fl (restrict P k0 G) κ ↔
      PhiSet m cfg fl P κ ∧ ∀ c a, κ c = .switch a k0 → G c a := by
  constructor
  · rintro ⟨pw, J, h⟩
    exact ⟨⟨pw, J, phiSol_of_restrict h⟩, fun c a hc => (h.site c a k0 hc).2 rfl⟩
  · rintro ⟨⟨pw, J, h⟩, hG⟩
    exact ⟨pw, J, phiSol_restrict h k0 G hG⟩

/--
**Splitting a symmetry-reduced problem by one input's lever site is sound, with no
condition on the pieces.** `R` is any optimality-preserving rule of the full instance
`P` (the mirror rule, `rust_mirror_rule_preserving`). If budget `b` is feasible in `P`,
then some group's restricted instance *with the same rule `R`* is feasible within `b`.
The groups only need to cover the `k0` lever sites of `P`; no group needs to be fixed by
any mirror.
-/
theorem split_budget (P : Pins Class Case Out) (R : (Pos → Kind Class) → Prop)
    (cost : (Pos → Kind Class) → Nat) (hR : OptPreserving (PhiSet m cfg fl P) R cost)
    (k0 : Class) (hk0 : P.input k0) (groups : List (Pos → Attach → Prop))
    (hcover : ∀ c a, P.inSite c a k0 → ∃ G ∈ groups, G c a) (b : Nat)
    (hfeas : ∃ κ, PhiSet m cfg fl P κ ∧ cost κ ≤ b) :
    ∃ G ∈ groups, ∃ κ, (PhiSet m cfg fl (restrict P k0 G) κ ∧ R κ) ∧ cost κ ≤ b := by
  obtain ⟨κ, hκ, hb⟩ := hfeas
  obtain ⟨κ', hκ', hR', hc⟩ := hR κ hκ
  obtain ⟨pw, J, hs⟩ := hκ'
  obtain ⟨c, a, hca⟩ := hs.inputs k0 hk0
  obtain ⟨G, hG, hGca⟩ := hcover c a (hs.site c a k0 hca)
  refine ⟨G, hG, κ', ⟨(phiSet_restrict_iff P k0 G κ').2 ⟨⟨pw, J, hs⟩, ?_⟩, hR'⟩,
    Nat.le_trans hc hb⟩
  intro c' a' hc'
  have hcc : c' = c := hs.unique c' c a' a k0 hc' hca
  subst hcc
  rw [hca] at hc'
  cases hc'
  exact hGca

/-- The refutation form: every group refuted with the rule refutes the budget in `P`. -/
theorem split_refutes (P : Pins Class Case Out) (R : (Pos → Kind Class) → Prop)
    (cost : (Pos → Kind Class) → Nat) (hR : OptPreserving (PhiSet m cfg fl P) R cost)
    (k0 : Class) (hk0 : P.input k0) (groups : List (Pos → Attach → Prop))
    (hcover : ∀ c a, P.inSite c a k0 → ∃ G ∈ groups, G c a) (b : Nat)
    (hleaves : ∀ G ∈ groups, ∀ κ, PhiSet m cfg fl (restrict P k0 G) κ → R κ → b < cost κ) :
    ∀ κ, PhiSet m cfg fl P κ → b < cost κ := by
  intro κ hκ
  refine Nat.lt_of_not_le fun hle => ?_
  obtain ⟨G, hG, κ', ⟨h1, h2⟩, h3⟩ :=
    split_budget P R cost hR k0 hk0 groups hcover b ⟨κ, hκ, hle⟩
  exact Nat.lt_irrefl _ (Nat.lt_of_lt_of_le (hleaves G hG κ' h1 h2) h3)

/-- L0's `LeaderClosed` hypothesis from an optimality-preserving rule. -/
theorem leaderClosed_of_optPreserving {S R : (Pos → Kind Class) → Prop}
    {cost : (Pos → Kind Class) → Nat} (h : OptPreserving S R cost) :
    XorSplit.LeaderClosed S (fun κ => S κ ∧ R κ) cost :=
  fun x hx =>
    let ⟨y, hy, hr, hc⟩ := h x hx
    ⟨y, ⟨hy, hr⟩, hc⟩

/-! ### How the box mirrors act on the restricted instances -/

theorem restrict_map (H : HInv) (P : Pins Class Case Out) (k0 : Class)
    (G : Pos → Attach → Prop) :
    (restrict P k0 G).map H = restrict (P.map H) k0 (fun c a => G (H.σ c) (H.gA a)) := rfl

/-- The (y, z) group of N4/L0: lever cells at height `z` and row `y`, any `x`, any
attachment (`fast_opt_l0.rs::site_groups`, `fast_opt_n4.rs` with `N4_SITES=yz`). -/
def yzGroup (y z : Int) : Pos → Attach → Prop := fun c _ => c.y = y ∧ c.z = z

section Free

variable (W L H : Nat) (on : Class → Case → Bool) (input : Class → Prop)
  (outClass : Out → Class) (k0 : Class)

/-- **The x mirror fixes every (y, z) piece.** -/
theorem yzRestrict_map_x (y z : Int) :
    (restrict (freePins W L H on input outClass) k0 (yzGroup y z)).map (mirrorX W) =
      restrict (freePins W L H on input outClass) k0 (yzGroup y z) := by
  rw [restrict_map, freePins_map_x]
  rfl

/-- **The y mirror sends piece (y, z) to piece (L − 1 − y, z)**, a different piece
whenever `2 y ≠ L − 1` (always for even `L`, e.g. the 2×6×4 box). -/
theorem yzRestrict_map_y (y z : Int) :
    (restrict (freePins W L H on input outClass) k0 (yzGroup y z)).map (mirrorY L) =
      restrict (freePins W L H on input outClass) k0 (yzGroup ((L : Int) - 1 - y) z) := by
  rw [restrict_map, freePins_map_y]
  congr 1
  funext c a
  apply propext
  simp only [yzGroup, mirrorY]
  constructor <;> intro h <;> omega

/-- **The xy mirror sends piece (y, z) to piece (L − 1 − y, z)** too. -/
theorem yzRestrict_map_xy (y z : Int) :
    (restrict (freePins W L H on input outClass) k0 (yzGroup y z)).map (mirrorXY W L) =
      restrict (freePins W L H on input outClass) k0 (yzGroup ((L : Int) - 1 - y) z) := by
  rw [restrict_map, freePins_map_xy]
  congr 1
  funext c a
  apply propext
  simp only [yzGroup, mirrorXY]
  constructor <;> intro h <;> omega

/-- The (y, z) groups of an `L × H` side, in `site_groups` key order. -/
def yzGroups (L H : Nat) : List (Pos → Attach → Prop) :=
  (List.range L).flatMap fun (y : Nat) => (List.range H).map fun (z : Nat) => yzGroup (y : Int) (z : Int)

/-- The (y, z) groups cover the free lever sites. -/
theorem yzGroups_cover (c : Pos) (a : Attach) (hc : (freePins W L H on input outClass).inSite c a k0) :
    ∃ G ∈ yzGroups L H, G c a := by
  simp only [freePins] at hc
  obtain ⟨⟨_, _, hy0, hyL, hz0, hzH⟩, _, _⟩ := hc
  refine ⟨yzGroup (c.y.toNat : Int) (c.z.toNat : Int), ?_, ?_⟩
  · simp only [yzGroups, List.mem_flatMap, List.mem_map, List.mem_range]
    exact ⟨c.y.toNat, by omega, c.z.toNat, by omega, rfl⟩
  · simp only [yzGroup]; omega

end Free

/-! ### The concrete 2×6×4 site lists of `XorSplit` (by `decide`) -/

section Concrete

open RedstoneFormal.XorSplit (Site defaultInputSites)

/-- `TORCH_ATTACH` indices (Bottom, East, West, North, South) under the x mirror. -/
def attX : Nat → Nat
  | 1 => 2
  | 2 => 1
  | a => a

/-- … and under the y mirror. -/
def attY : Nat → Nat
  | 3 => 4
  | 4 => 3
  | a => a

def siteX (W : Nat) (s : Site) : Site := (W - 1 - s.1, s.2.1, s.2.2.1, attX s.2.2.2)
def siteY (L : Nat) (s : Site) : Site := (s.1, L - 1 - s.2.1, s.2.2.1, attY s.2.2.2)
def siteXY (W L : Nat) (s : Site) : Site := siteX W (siteY L s)

/-- Two site lists contain the same sites. -/
def sameSites (g h : List Site) : Bool := g.all h.contains && h.all g.contains

/-- The (y, z) group of `XorSplit.yzGroups`. -/
def xorGroup (y z : Nat) : List Site :=
  (defaultInputSites 2 6 4).filter fun s => s.2.1 == y && s.2.2.1 == z

theorem xorGroup_eq : XorSplit.yzGroups 2 6 4 =
    (List.range 6).flatMap fun y => (List.range 4).map fun z => xorGroup y z := rfl

/-- The three mirrors fix the whole default site list of the 2×6×4 box. -/
theorem xor_sites_fixed :
    (sameSites ((defaultInputSites 2 6 4).map (siteX 2)) (defaultInputSites 2 6 4) &&
     sameSites ((defaultInputSites 2 6 4).map (siteY 6)) (defaultInputSites 2 6 4) &&
     sameSites ((defaultInputSites 2 6 4).map (siteXY 2 6)) (defaultInputSites 2 6 4)) = true := by
  decide +kernel

/-- **The x mirror fixes each of the 24 groups.** -/
theorem xor_groups_x_fixed :
    ((List.range 6).all fun y => (List.range 4).all fun z =>
      sameSites ((xorGroup y z).map (siteX 2)) (xorGroup y z)) = true := by
  decide +kernel

/-- **The y mirror sends group (y, z) onto group (5 − y, z)** … -/
theorem xor_groups_y_paired :
    ((List.range 6).all fun y => (List.range 4).all fun z =>
      sameSites ((xorGroup y z).map (siteY 6)) (xorGroup (5 - y) z)) = true := by
  decide +kernel

/-- … **and fixes none of them** (every image misses a site of the group). -/
theorem xor_groups_y_moved :
    ((List.range 6).all fun y => (List.range 4).all fun z =>
      !sameSites ((xorGroup y z).map (siteY 6)) (xorGroup y z)) = true := by
  decide +kernel

/-- The xy mirror also pairs group (y, z) with group (5 − y, z) … -/
theorem xor_groups_xy_paired :
    ((List.range 6).all fun y => (List.range 4).all fun z =>
      sameSites ((xorGroup y z).map (siteXY 2 6)) (xorGroup (5 - y) z)) = true := by
  decide +kernel

/-- … and fixes none of them. -/
theorem xor_groups_xy_moved :
    ((List.range 6).all fun y => (List.range 4).all fun z =>
      !sameSites ((xorGroup y z).map (siteXY 2 6)) (xorGroup y z)) = true := by
  decide +kernel

/-- N4's `N4_SITES=z` split (by height only, `split_input_sites_partition_keeps_the_optimum`
uses the same key) is fixed by all three mirrors. -/
def xorZGroup (z : Nat) : List Site := (defaultInputSites 2 6 4).filter fun s => s.2.2.1 == z

theorem xor_zgroups_fixed :
    ((List.range 4).all fun z =>
      sameSites ((xorZGroup z).map (siteX 2)) (xorZGroup z) &&
      sameSites ((xorZGroup z).map (siteY 6)) (xorZGroup z) &&
      sameSites ((xorZGroup z).map (siteXY 2 6)) (xorZGroup z)) = true := by
  decide +kernel

end Concrete

/-! ## Item 6: the Rust lex-leader bit chain -/

section Chain

/-- The clauses of rule "대칭 제거: 상자를 뒤집은 배치 가운데 사전순으로 앞선 것만" for one
mirror `g`, with `same i` for `Same[g, i]`, `xs[i]`/`ys[i]` for the rule's `x`/`y` at the
`i`-th tuple: `Same[g, 0]` (only grounded when there is a tuple), `Same ∧ x → y`,
`Same ∧ (x ↔ y) → Same[g, i + 1]`. -/
def ChainHolds (xs ys : List Bool) (same : Nat → Bool) : Prop :=
  (xs ≠ [] → same 0 = true) ∧
  ∀ i (hx : i < xs.length) (hy : i < ys.length),
    (same i = true → xs[i] = true → ys[i] = true) ∧
    (same i = true → xs[i] = ys[i] → same (i + 1) = true)

/-- The rule's clauses for one mirror have a model in the `Same` variables. -/
def ChainSat (xs ys : List Bool) : Prop := ∃ same, ChainHolds xs ys same

/-- The step clauses alone, with `same 0` forced. -/
def Steps (xs ys : List Bool) (same : Nat → Bool) : Prop :=
  same 0 = true ∧ ∀ i (hx : i < xs.length) (hy : i < ys.length),
    (same i = true → xs[i] = true → ys[i] = true) ∧
    (same i = true → xs[i] = ys[i] → same (i + 1) = true)

theorem lexLe_of_chain : ∀ (xs ys : List Bool) (same : Nat → Bool),
    same 0 = true → (∀ i (hx : i < xs.length) (hy : i < ys.length),
      (same i = true → xs[i] = true → ys[i] = true) ∧
      (same i = true → xs[i] = ys[i] → same (i + 1) = true)) →
    lexLe xs ys = true
  | [], _, _, _, _ => by cases ‹List Bool› <;> rfl
  | _ :: _, [], _, _, _ => rfl
  | x :: xs, y :: ys, same, h0, hs => by
    have ⟨hxy, hnext⟩ := hs 0 (by simp) (by simp)
    simp only [List.getElem_cons_zero] at hxy hnext
    by_cases he : x = y
    · subst he
      have ih := lexLe_of_chain xs ys (fun i => same (i + 1)) (hnext h0 rfl) (fun i hx hy => by
        have := hs (i + 1) (by simp; omega) (by simp; omega)
        simpa using this)
      simp [lexLe, ih]
    · have hx : x = false := by
        cases x <;> cases y <;> simp_all
      subst hx
      have : y = true := by cases y <;> simp_all
      subst this
      rfl

theorem steps_of_lexLe : ∀ (xs ys : List Bool), lexLe xs ys = true →
    ∃ same, Steps xs ys same
  | [], _, _ => ⟨fun _ => true, rfl, fun i hx => absurd hx (by simp)⟩
  | _ :: _, [], _ => ⟨fun _ => true, rfl, fun i _ hy => absurd hy (by simp)⟩
  | x :: xs, y :: ys, h => by
    simp only [lexLe, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq] at h
    obtain ⟨hxy, hrest⟩ := h
    by_cases he : x = y
    · subst he
      have hl : lexLe xs ys = true := by simpa using hrest
      obtain ⟨same, h0, hs⟩ := steps_of_lexLe xs ys hl
      refine ⟨fun i => if i = 0 then true else same (i - 1), rfl, ?_⟩
      intro i hx hy
      cases i with
      | zero =>
        simp only [List.getElem_cons_zero]
        exact ⟨fun _ h => h, fun _ _ => by simpa using h0⟩
      | succ i =>
        have := hs i (by simpa using hx) (by simpa using hy)
        simpa using this
    · refine ⟨fun i => i == 0, rfl, ?_⟩
      intro i hx hy
      cases i with
      | zero =>
        simp only [List.getElem_cons_zero]
        refine ⟨fun _ h => ?_, fun _ h => absurd h he⟩
        cases x <;> cases y <;> simp_all
      | succ i => exact ⟨fun h => by simp at h, fun h => by simp at h⟩

/-- **The rule's clauses for one mirror are satisfiable iff `xs ≤lex ys`.** -/
theorem chainSat_iff_lexLe (xs ys : List Bool) : ChainSat xs ys ↔ lexLe xs ys = true := by
  constructor
  · rintro ⟨same, h0, hs⟩
    cases xs with
    | nil => cases ys <;> rfl
    | cons x xs => exact lexLe_of_chain _ ys same (h0 (by simp)) hs
  · intro h
    obtain ⟨same, h0, hs⟩ := steps_of_lexLe xs ys h
    exact ⟨same, fun _ => h0, hs⟩

/-- Dropping positions where both lists agree does not change the comparison (the Rust
tuples skip the cells a mirror fixes). -/
theorem lexLe_filter {β : Type} (p : β → Bool) (u v : β → Bool) :
    ∀ cs : List β, (∀ c ∈ cs, p c = false → u c = v c) →
      lexLe ((cs.filter p).map u) ((cs.filter p).map v) = lexLe (cs.map u) (cs.map v)
  | [], _ => rfl
  | c :: cs, h => by
    have ih := lexLe_filter p u v cs (fun d hd => h d (List.mem_cons_of_mem _ hd))
    cases hp : p c
    · have he := h c (List.mem_cons_self ..) hp
      simp only [List.filter_cons, hp, Bool.false_eq_true, ite_false, List.map_cons, ih]
      simp only [lexLe, he, bne_self_eq_false, Bool.false_or]
      cases v c <;> rfl
    · simp only [List.filter_cons, hp, ite_true, List.map_cons, lexLe, ih]

/-- The torch bit (`mirror_torches`, the default `BoxSymmetry { torches: true }`). -/
def torchBit : Kind Class → Bool
  | .torch _ => true
  | _ => false

/-- The filled bit (`not Kind[c] is Air`). -/
def fillBit : Kind Class → Bool
  | .air => false
  | _ => true

theorem torchBit_gK (H : HInv) (k : Kind Class) : torchBit (H.gK k) = torchBit k := by
  cases k <;> rfl

theorem fillBit_gK (H : HInv) (k : Kind Class) : fillBit (H.gK k) = fillBit k := by
  cases k <;> rfl

variable (cells : List Pos) (bit : Kind Class → Bool)

/-- The rule's `x` column for mirror `H`: the cells `H` moves, in `cells` order. -/
def rustXs (H : HInv) (κ : Pos → Kind Class) : List Bool :=
  (cells.filter fun c => c != H.σ c).map fun c => bit (κ c)

/-- The rule's `y` column: the bit of the mirror cell `m = σ c`. -/
def rustYs (H : HInv) (κ : Pos → Kind Class) : List Bool :=
  (cells.filter fun c => c != H.σ c).map fun c => bit (κ (H.σ c))

/-- The key: bits of every cell in `cells` order, read as a binary number. -/
def key (κ : Pos → Kind Class) : Nat := bin (cells.map fun c => bit (κ c))

/-- **The Rust chain for mirror `H` is satisfiable iff `key κ ≤ key (H κ)`.** -/
theorem chainSat_iff_key (H : HInv) (hbit : ∀ k, bit (H.gK k) = bit k)
    (κ : Pos → Kind Class) :
    ChainSat (rustXs cells bit H κ) (rustYs cells bit H κ) ↔
      key cells bit κ ≤ key cells bit (H.kmap κ) := by
  have hk : (cells.map fun c => bit (H.kmap κ c)) = cells.map fun c => bit (κ (H.σ c)) := by
    simp only [HInv.kmap, hbit]
  rw [chainSat_iff_lexLe, key, key, hk, ← lexLe_iff_bin_le _ _ (by simp)]
  unfold rustXs rustYs
  rw [lexLe_filter]
  intro c _ hc
  simp only [bne_eq_false_iff_eq] at hc
  rw [← hc]

/-- The Rust mirror rule for a list of mirrors: every mirror's chain is satisfiable. -/
def RustMirrorRule (hs : List HInv) (κ : Pos → Kind Class) : Prop :=
  ∀ H ∈ hs, ChainSat (rustXs cells bit H κ) (rustYs cells bit H κ)

/--
**The Rust mirror rule keeps the optimum relative to the Lean Φ.** For any cell order
(`mirror_tuples`: height first, or `length_first`), any bit (torch or filled) the mirrors
keep, and any sub-list of the x, y and xy mirrors (`x_only`, or a mirror skipped for a
one-cell-wide box), the rule as grounded from rsdsl is optimality preserving on the free
instance, in every mode `PhiSol` covers.
-/
theorem rust_mirror_rule_preserving (W L H : Nat) (on : Class → Case → Bool)
    (input : Class → Prop) (outClass : Out → Class) (hbit : ∀ (G : HInv) k, bit (G.gK k) = bit k)
    (hs : List HInv) (hhs : ∀ G ∈ hs, G = mirrorX W ∨ G = mirrorY L ∨ G = mirrorXY W L) :
    OptPreserving (PhiSet m cfg fl (freePins W L H on input outClass))
      (RustMirrorRule cells bit hs) (blocks W L H) := by
  apply mirror_rule_preserving W L H on input outClass (key cells bit) (hs.map fun G => G.kmap)
  · intro g hg
    obtain ⟨G, hG, rfl⟩ := List.mem_map.1 hg
    rcases hhs G hG with rfl | rfl | rfl <;> simp [boxMirrors]
  · intro κ hκ G hG
    exact (chainSat_iff_key cells bit G (hbit G) κ).2 (hκ _ (List.mem_map_of_mem hG))

/-- `LeaderClosed` of L0 for the Lean Φ of the free instance and the Rust mirror rule. -/
theorem leaderClosed_free (W L H : Nat) (on : Class → Case → Bool)
    (input : Class → Prop) (outClass : Out → Class) (hbit : ∀ (G : HInv) k, bit (G.gK k) = bit k)
    (hs : List HInv) (hhs : ∀ G ∈ hs, G = mirrorX W ∨ G = mirrorY L ∨ G = mirrorXY W L) :
    XorSplit.LeaderClosed (PhiSet m cfg fl (freePins W L H on input outClass))
      (fun κ => PhiSet m cfg fl (freePins W L H on input outClass) κ ∧
        RustMirrorRule cells bit hs κ) (blocks W L H) :=
  leaderClosed_of_optPreserving
    (rust_mirror_rule_preserving cells bit W L H on input outClass hbit hs hhs)

/--
**The N4/L0 split under the mirror rule, relative to the Lean Φ.** In the free instance
of a `W × L × H` box, with the Rust mirror rule (any order, bit and mirror sub-list),
splitting input `k0` by (y, z) of its lever: if every piece with the rule has no layout
of at most `b` blocks, the free instance has none. The pieces are not mirror invariant
(`yzRestrict_map_y`); the rule stays sound because it is the full instance's rule.
-/
theorem yz_split_refutes (W L H : Nat) (on : Class → Case → Bool) (input : Class → Prop)
    (outClass : Out → Class) (hbit : ∀ (G : HInv) k, bit (G.gK k) = bit k)
    (hs : List HInv) (hhs : ∀ G ∈ hs, G = mirrorX W ∨ G = mirrorY L ∨ G = mirrorXY W L)
    (k0 : Class) (hk0 : input k0) (b : Nat)
    (hleaves : ∀ G ∈ yzGroups L H, ∀ κ,
      PhiSet m cfg fl (restrict (freePins W L H on input outClass) k0 G) κ →
      RustMirrorRule cells bit hs κ → b < blocks W L H κ) :
    ∀ κ, PhiSet m cfg fl (freePins W L H on input outClass) κ → b < blocks W L H κ :=
  split_refutes _ _ _ (rust_mirror_rule_preserving cells bit W L H on input outClass hbit hs hhs)
    k0 hk0 (yzGroups L H) (yzGroups_cover W L H on input outClass k0) b hleaves

end Chain

end RedstoneFormal.Domain.PhiMirrorTrust
