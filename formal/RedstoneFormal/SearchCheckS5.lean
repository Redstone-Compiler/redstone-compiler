import RedstoneFormal.SearchCheckS4
import RedstoneFormal.TreeLibraryPhi

/-!
# Track S5: search proof trees over exact (default-Φ-restricted) layouts

The S0–S4 checkers prove `NoLayoutWithin I b` over **all** physical layouts. The
default-Φ optimum is an optimum of a narrower class: a default-mode Φ solution
decodes to a realizing layout that is also `DustExact` (`LibPhi.phi_default_exact`:
in every settled state, every relation into a lit dust delivers). The physical
8-block NAND is not `DustExact` (`LibPhi.nand8_not_default_phi`), so no S0–S4 tree
can certify the default-Φ NAND optimum 9, and none can refute XOR2 2x6x4 at budgets
14–19 (a 14-block physical witness exists, PR #119).

**Exact layouts** (`ExactLayout`): `Realizes I w ∧ DustExact w`. Every decoded
default-Φ solution is one, with the same block count (`exactLayout_of_phi`). The
checker of this file refutes `NoExactLayoutWithin I b` (`LibPhi`), and with a
default-Φ witness one block above that is the default-Φ optimum
(`phiOpt_default_of_checkS5`, through `LibPhi.phiOpt_default_of_exact`).

**New leaves** (all proved here, none reads the budget except `xsem`):

* `xsem`: a determined world (`detOk`) with a settled state, under some lever input,
  in which a lit dust has a non-delivering feeder (`violB`). Any input works:
  `DustExact` quantifies over every input and every settled state.
* `xcomp`: the same for the world restricted to a closed component (S4's `closedOk`).
  The restricted state is merged with a settled state of the rest
  (`cellSettled_mergeB_in/out`), and the violation reads only cells of the
  component and their faces (`feeds_dust_rb`, `viol_transfer`).
* `xdrv` (the **drive leaf**, a partial-assignment leaf): a lever `l`, walks of
  decided dust from a dust next to `l`, each step a dust–dust relation in every
  extension (flat, or a stair whose lower cell cannot have a solid above it). With
  `l`'s bit set, `l` lights the first dust and `DustExact` lights every walk cell
  (`walk_lit`). It ends at
  - another lever next to the last cell: it must deliver, so it is on; with every
    input bit relevant (`allRel`) the two levers read different bits
    (`bits_distinct`, a pigeonhole on the `n` levers), so it is off — or
  - a decided torch next to the last cell (not under it): it must be lit, but its
    support block is powered, because a walk cell stands on it (`top`) or `l` hangs
    on it (`lev`).

The old leaves stay sound: they refute every realizing layout. Lemmas (`ref`) are
kept; the mirror reference `mref` is dropped (no mirror invariance of `DustExact`
is proved).

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Search.Core

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Search
open RedstoneFormal.Geo RedstoneFormal.Search.Lib
open RedstoneFormal.Search.LibPhi (DustExact NoExactLayoutWithin PhiAdm PhiOpt phiBlocks
  realizes_of_phiAdm phi_default_exact phiWitOk phiWitOk_sound phiOpt_default_of_exact)

/-! ## The exact layouts -/

/-- **Exact layouts**: realizing layouts in which every relation into a lit dust
delivers, in every settled state (`LibPhi.DustExact`). -/
def ExactLayout (I : Instance) (w : World) : Prop := Realizes I w ∧ DustExact w

theorem noExact_iff {I : Instance} {b : Nat} :
    NoExactLayoutWithin I b ↔ ¬ ∃ w, ExactLayout I w ∧ blocks w I.box.cells ≤ b := by
  unfold NoExactLayoutWithin ExactLayout
  constructor
  · rintro h ⟨w, ⟨h1, h2⟩, h3⟩; exact h ⟨w, h1, h2, h3⟩
  · rintro h ⟨w, h1, h2, h3⟩; exact h ⟨w, ⟨h1, h2⟩, h3⟩

/-- **Default-Φ solutions are exact layouts** with the same block count. -/
theorem exactLayout_of_phi {cfg : OrderConfig} {fl : PhiMirror.Flags} {bx : Box} {n : Nat}
    {masks : List Nat} {κ : Pos → Kind Nat} (h : PhiAdm Mode.formula cfg fl bx n masks κ) :
    ExactLayout (ttInst bx n masks) (decode κ) ∧ blocks (decode κ) bx.cells = phiBlocks bx κ := by
  obtain ⟨hr, hb⟩ := realizes_of_phiAdm modeOK_formula h
  exact ⟨⟨hr, phi_default_exact h⟩, hb⟩

/-! ## Violations of `DustExact` in a state -/

def sourcesAll : List Source := [.dust, .torch, .repeater, .solid, .switch]

/-- The cells that can feed dust at `t`: its faces and its diagonal stairs. -/
def feedCands (t : Pos) : List Pos := Dir6.all.map t.step ++ diagOf t

/-- A lit dust at `t` with a feeder that does not deliver. -/
def violAt (w : World) (st : State) (t : Pos) : Bool :=
  (w t).isDust && decide (st.level t > 0) &&
    (feedCands t).any fun s => sourcesAll.any fun f =>
      feeds w s t f .dust && !physDelivers w st s f .dust

def violB (w : World) (st : State) (cells : List Pos) : Bool := cells.any (violAt w st)

theorem not_exact_of_violAt {w : World} {st : State} {inp : Pos → Bool} {t : Pos}
    (hs : Settled w st inp) (h : violAt w st t = true) (hx : DustExact w) : False := by
  simp only [violAt, Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true,
    Bool.not_eq_true'] at h
  obtain ⟨⟨-, hlev⟩, s, -, f, -, hf, hd⟩ := h
  rw [hx inp st hs s t f hf hlev] at hd
  cases hd

/-! ## The semantic leaves `xsem` and `xcomp` -/

/-- The lever input of vector number `j`: switch `k` of `L` reads bit `k` of `j`. -/
def xInp (L : List Pos) (j : Nat) : Pos → Bool := lk L ((List.range L.length).map j.testBit) false

/-- The hinted state (vector number, state hint) is settled under its lever input and
violates `DustExact` at a cell of `cells`. -/
def xStateOk (bx : Box) (w : World) (jh : Nat × Hint) (cells : List Pos) : Bool :=
  let inp := xInp (switches bx w) jh.1
  let st := hintState bx w jh.2
  settledOn w st inp bx.cells && violB w st cells

theorem xStateOk_sound {bx : Box} {w : World} {jh : Nat × Hint} {cells : List Pos}
    (hfin : FiniteWorld w bx.cells) (hx : DustExact w) (h : xStateOk bx w jh cells = true) :
    False := by
  simp only [xStateOk, Bool.and_eq_true] at h
  obtain ⟨hs, hv⟩ := h
  obtain ⟨t, -, ht⟩ := List.any_eq_true.1 hv
  exact not_exact_of_violAt (settled_of_settledOn hfin hs) ht hx

/-- **The exact semantic leaf**: a determined world with a settled, non-exact state. -/
def xsemOk (I : Instance) (b : Nat) (jh : Nat × Hint) (d : Dom) : Bool :=
  detOk I b d && xStateOk I.box (arrWorld I.box (kindsArr I.box d)) jh I.box.cells

theorem xsemOk_sound {I : Instance} {w : World} {b : Nat} {d : Dom} {jh : Nat × Hint}
    (hreal : Realizes I w) (hx : DustExact w) (hb : blocks w I.box.cells ≤ b)
    (hext : Ext d w) (h : xsemOk I b jh d = true) : False := by
  simp only [xsemOk, Bool.and_eq_true] at h
  have hw : w = arrWorld I.box (kindsArr I.box d) := det_world hreal hb hext h.1
  rw [← hw] at h
  exact xStateOk_sound hreal.finite hx h.2

theorem feeds_src_ne_air {v : World} {s t : Pos} {f : Source} (h : feeds v s t f .dust = true) :
    v s ≠ .air := by
  intro hs
  cases f <;> simp [feeds, hard, hs, Block.isDust, Block.isTorch, Block.isSolid] at h

section Transfer

variable {w : World} {k : Pos → Bool} (hk : Closed w k)
include hk

/-- The relations into dust between two non-air cells of a closed set are the same
in the restricted world. -/
theorem feeds_dust_rb {s t : Pos} (hs : k s = true) (hsn : w s ≠ .air) (ht : k t = true)
    (htn : w t ≠ .air) (f : Source) :
    feeds (restrictB w k) s t f .dust = feeds w s t f .dust := by
  have hs' : restrictB w k s = w s := rb_in hk hs
  have ht' : restrictB w k t = w t := rb_in hk ht
  have hsf : ∀ e, restrictB w k (s.step e) = w (s.step e) := rb_face hk hs hsn
  have htf : ∀ e, restrictB w k (t.step e) = w (t.step e) := rb_face hk ht htn
  cases f with
  | dust => simp only [feeds, hs', ht', hsf, htf]
  | torch => simp only [feeds, hs', ht']
  | repeater => simp only [feeds]; rw [hs']; split <;> simp only [ht']
  | solid => simp only [feeds, hard, Pos.step4, hs', ht', hsf]
  | switch => simp only [feeds]; rw [hs']; split <;> simp only [ht']

/-- A violation in the restricted world, with any state outside the closed set, is a
violation in `w`. -/
theorem viol_transfer {st s0 : State} {t : Pos} (h : violAt (restrictB w k) st t = true) :
    violAt w (mergeB k st s0) t = true := by
  simp only [violAt, Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true,
    Bool.not_eq_true'] at h ⊢
  obtain ⟨⟨htd, hlev⟩, s, hsc, f, hfm, hf, hd⟩ := h
  have hkt : k t = true := by
    cases hkt : k t with
    | true => rfl
    | false => simp [restrictB, hkt, Block.isDust] at htd
  have hsr := feeds_src_ne_air hf
  have hks : k s = true := by
    cases hks : k s with
    | true => rfl
    | false => exact absurd (by simp [restrictB, hks]) hsr
  have ht' : restrictB w k t = w t := rb_in hk hkt
  have hs' : restrictB w k s = w s := rb_in hk hks
  have htn : w t ≠ .air := by rw [← ht']; exact isDust_ne_air htd
  have hsn : w s ≠ .air := by rw [← hs']; exact hsr
  have hga : GateAgree (restrictB w k) (mergeB k st s0) st := by
    intro q hq; simp [mergeB, gate_in hq]
  refine ⟨⟨by rw [← ht']; exact htd, by simp [mergeB, hkt, hlev]⟩, s, hsc, f, hfm,
    by rw [← feeds_dust_rb hk hks hsn hkt htn]; exact hf, ?_⟩
  have hsol : (w s).isSolid = true → k s = true := fun _ => hks
  cases f with
  | dust => simpa [physDelivers, mergeB, hks] using hd
  | solid =>
    simp only [physDelivers] at hd ⊢
    rw [← strong_rb hk hs' hsol, strongPowered_congr hga]
    exact hd
  | torch => simpa [physDelivers, mergeB, hks] using hd
  | repeater => simpa [physDelivers, mergeB, hks] using hd
  | switch => simpa [physDelivers, mergeB, hks] using hd

end Transfer

/-- **The exact closed-component leaf**: `km` is closed and the world restricted to it
has a settled, non-exact state. -/
def xcompOk (I : Instance) (jh : Nat × Hint) (d : Dom) (km : Nat) : Bool :=
  closedOk I.box d km && xStateOk I.box (kWorld I.box d km) jh I.box.cells

theorem xcompOk_sound {I : Instance} {w : World} {d : Dom} {km : Nat} {jh : Nat × Hint}
    (hreal : Realizes I w) (hx : DustExact w) (hext : Ext d w) (h : xcompOk I jh d km = true) :
    False := by
  simp only [xcompOk, Bool.and_eq_true] at h
  obtain ⟨hcl, h⟩ := h
  have hk : Closed w (inK I.box km) := closedOk_closed hext hcl
  rw [kWorld_eq hext hcl] at h
  simp only [xStateOk, Bool.and_eq_true] at h
  obtain ⟨hs, hv⟩ := h
  have hfin := hreal.finite
  have hfinv : FiniteWorld (restrictB w (inK I.box km)) I.box.cells := by
    intro p hp; simp [restrictB, hfin p hp]
  have hsv := settled_of_settledOn hfinv hs
  obtain ⟨-, -, -, -, -, ls, enc, outs, -, -, -, -, hex, -, -⟩ := hreal
  obtain ⟨s0, hs0⟩ := hex 0
  let k := inK I.box km
  let inp := xInp (switches I.box (restrictB w k)) jh.1
  let st := hintState I.box (restrictB w k) jh.2
  let inp' : Pos → Bool := fun p => if k p then inp p else enc 0 p
  have hm : Settled w (mergeB k st s0) inp' := by
    intro p
    cases hp : k p with
    | true =>
      rw [cellSettled_mergeB_in hk hp, cellSettled_restrict hk hp,
        cellSettled_input (j := inp) (fun _ _ => by simp [inp', hp])]
      exact hsv p
    | false =>
      rw [cellSettled_mergeB_out hk hp, cellSettled_input (j := enc 0) (fun _ _ => by simp [inp', hp])]
      exact hs0 p
  obtain ⟨t, -, ht⟩ := List.any_eq_true.1 hv
  exact not_exact_of_violAt hm (viol_transfer hk ht) hx

/-! ## The drive leaf `xdrv` -/

/-- Every kind the mask allows is a switch (and it allows one). -/
def leverM (m : Nat) : Bool := m != 0 && (m &&& (allKinds ^^^ switchMask)) == 0

theorem switch_of_kindIdx {b : Block} (h : switchMask.testBit (kindIdx b) = true) :
    ∃ a, b = .switch a := by
  rcases b with _ | _ | _ | a | d | a
  · exact absurd h (by decide)
  · exact absurd h (by decide)
  · exact absurd h (by decide)
  · rcases a with _ | d
    · exact absurd h (by decide)
    · cases d <;> exact absurd h (by decide)
  · cases d <;> exact absurd h (by decide)
  · exact ⟨a, rfl⟩

section Drive

variable {I : Instance} {w : World} {d : Dom}

theorem switch_of_leverM (hext : Ext d w) {p : Pos} (h : leverM (d p) = true) :
    ∃ a, w p = .switch a := by
  apply switch_of_kindIdx
  have h1 := hext p
  simp only [leverM, Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at h
  have h2 : (d p &&& (allKinds ^^^ switchMask)).testBit (kindIdx (w p)) = false := by
    rw [h.2]; simp
  rw [Nat.testBit_and, Nat.testBit_xor, allKinds_testBit, h1] at h2
  simpa using h2

theorem dust_of_mask (hext : Ext d w) {p : Pos} (h : d p = dustOnly) : w p = .dust := by
  have h1 := hext p
  rw [h] at h1
  exact (maskKind_of_testBit (m := dustOnly) (by decide) h1).symm

theorem not_solid_of_mask (hext : Ext d w) {p : Pos} (h : (d p).testBit 1 = false) :
    (w p).isSolid = false := by
  cases hw : w p with
  | solid =>
    have := hext p
    rw [hw] at this
    change (d p).testBit 1 = true at this
    rw [h] at this; cases this
  | _ => rfl

end Drive

/-- `b` feeds dust `a` (dust–dust) in every extension, and `b` is decided dust. -/
def linkOk (d : Dom) (a b : Pos) : Bool :=
  d b == dustOnly && Dir4.all.any fun e => a == b.step4 e ||
    (a == (b.step4 e).step .up && !(d (b.step .up)).testBit 1) ||
    (b == (a.step4 e).step .up && !(d (a.step .up)).testBit 1)

/-- Consecutive cells linked. -/
def chainOk (d : Dom) : Pos → List Pos → Bool
  | _, [] => true
  | a, b :: rest => linkOk d a b && chainOk d b rest

/-- `l` is a face neighbour of `c`. -/
def nextTo (c l : Pos) : Bool := Dir6.all.any fun e => c.step e == l

/-- A walk of decided dust from a dust next to the lever `l`. -/
def walkOk (d : Dom) (l : Pos) : List Pos → Bool
  | [] => false
  | c :: rest => d c == dustOnly && nextTo c l && chainOk d c rest

/-- The decided torch at `q`. -/
def torchAt (d : Dom) (q : Pos) : Option Attach :=
  if decided (d q) then (match maskKind (d q) with | .torch a => some a | _ => none) else none

/-- The decided switch at `q`. -/
def switchAt (d : Dom) (q : Pos) : Option Attach :=
  if decided (d q) then (match maskKind (d q) with | .switch a => some a | _ => none) else none

/-- Every input bit changes some output. -/
def allRel (I : Instance) : Bool :=
  (List.range I.n).all fun j => I.outs.any fun f => (depBits I.n f).contains j

/-- `c` is a face neighbour of `q`, not the one above. -/
def belowOk (c q : Pos) : Bool := Dir6.all.any fun e => e != .up && c == q.step e

/-- How a drive leaf ends (`docs/search_driver.md` §9). -/
inductive XEnd where
  /-- Another lever next to the last cell. -/
  | lever (q : Pos)
  /-- A torch next to the last cell whose support block lies under a walk cell. -/
  | top (q : Pos)
  /-- A torch next to the last cell whose support block the lever hangs on. -/
  | lev (q : Pos)
  deriving Repr

def endOk (I : Instance) (d : Dom) (l : Pos) (walks : List (List Pos)) (c : Pos) : XEnd → Bool
  | .lever q => q != l && leverM (d q) && nextTo c q && allRel I
  | .top q =>
    match torchAt d q with
    | some a => belowOk c q && walks.any fun wk => wk.contains ((q.step a.dir).step .up)
    | none => false
  | .lev q =>
    match torchAt d q, switchAt d l with
    | some a, some b => belowOk c q && l.step b.dir == q.step a.dir
    | _, _ => false

/-- **The drive leaf.** -/
def xdrvOk (I : Instance) (d : Dom) (l : Pos) (walks : List (List Pos)) (e : XEnd) : Bool :=
  leverM (d l) && walks.all (walkOk d l) &&
    match walks.head?.bind List.getLast? with
    | some c => endOk I d l walks c e
    | none => false

section DriveSound

variable {I : Instance} {w : World} {d : Dom}

theorem torchAt_spec (hext : Ext d w) {q : Pos} {a : Attach} (h : torchAt d q = some a) :
    w q = .torch a := by
  unfold torchAt at h
  split at h
  · rename_i hd
    rw [← maskKind_of_testBit hd (hext q)]
    split at h
    · rename_i a' heq; cases h; exact heq
    · cases h
  · cases h

theorem switchAt_spec (hext : Ext d w) {q : Pos} {a : Attach} (h : switchAt d q = some a) :
    w q = .switch a := by
  unfold switchAt at h
  split at h
  · rename_i hd
    rw [← maskKind_of_testBit hd (hext q)]
    split at h
    · rename_i a' heq; cases h; exact heq
    · cases h
  · cases h

theorem feeds_of_linkOk (hext : Ext d w) {a b : Pos} (ha : w a = .dust) (h : linkOk d a b = true) :
    w b = .dust ∧ feeds w b a .dust .dust = true := by
  simp only [linkOk, Bool.and_eq_true, beq_iff_eq, List.any_eq_true, Bool.or_eq_true,
    Bool.not_eq_true'] at h
  obtain ⟨hb, e, he, h⟩ := h
  have hwb := dust_of_mask hext hb
  refine ⟨hwb, ?_⟩
  simp only [feeds, hwb, ha, Block.isDust, Bool.true_and, List.any_eq_true, Bool.or_eq_true,
    Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true']
  refine ⟨e, he, ?_⟩
  rcases h with (h | ⟨h1, h2⟩) | ⟨h1, h2⟩
  · exact Or.inl (Or.inl h)
  · exact Or.inl (Or.inr ⟨h1, not_solid_of_mask hext h2⟩)
  · exact Or.inr ⟨h1, not_solid_of_mask hext h2⟩

variable {st : State} {inp : Pos → Bool}

theorem chain_lit (hext : Ext d w) (hx : DustExact w) (hs : Settled w st inp) :
    ∀ (rest : List Pos) (a : Pos), w a = .dust → st.level a > 0 → chainOk d a rest = true →
      ∀ c ∈ rest, w c = .dust ∧ st.level c > 0
  | [], _, _, _, _ => by simp
  | b :: rest, a, ha, hl, h => by
    simp only [chainOk, Bool.and_eq_true] at h
    obtain ⟨hwb, hf⟩ := feeds_of_linkOk hext ha h.1
    have hlb : st.level b > 0 := by
      have := hx inp st hs b a .dust hf hl
      simpa [physDelivers] using this
    intro c hc
    rcases List.mem_cons.1 hc with rfl | hc
    · exact ⟨hwb, hlb⟩
    · exact chain_lit hext hx hs rest b hwb hlb h.2 c hc

theorem lit_of_lever (hs : Settled w st inp) {c l : Pos} (hc : w c = .dust) (hn : nextTo c l = true)
    {a : Attach} (hl : w l = .switch a) (hon : st.lit l = true) : st.level c > 0 := by
  obtain ⟨e, he, hel⟩ := List.any_eq_true.1 hn
  have hel' : c.step e = l := beq_iff_eq.1 hel
  have hd : drivesDust w st c e = true := by simp [drivesDust, hel', hl, hon]
  have hany : Dir6.all.any (drivesDust w st c) = true := List.any_eq_true.2 ⟨e, he, hd⟩
  have := hs c
  simp only [cellSettled, hc, beq_iff_eq] at this
  rw [this]
  simp [dustTarget, hany]

theorem walk_lit (hext : Ext d w) (hx : DustExact w) (hs : Settled w st inp) {l : Pos} {a : Attach}
    (hl : w l = .switch a) (hon : st.lit l = true) :
    ∀ {wk : List Pos}, walkOk d l wk = true → ∀ c ∈ wk, w c = .dust ∧ st.level c > 0
  | [], h => by simp [walkOk] at h
  | c0 :: rest, h => by
    simp only [walkOk, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨hc0, hn⟩, hch⟩ := h
    have hw0 := dust_of_mask hext hc0
    have hl0 := lit_of_lever hs hw0 hn hl hon
    intro c hc
    rcases List.mem_cons.1 hc with rfl | hc
    · exact ⟨hw0, hl0⟩
    · exact chain_lit hext hx hs rest c0 hw0 hl0 hch c hc

end DriveSound

/-! ### Different levers read different bits -/

/-- A bit some output depends on is read by a lever. -/
theorem lever_cover {w : World} {n : Nat} {ls : List Pos} {enc : Nat → Pos → Bool}
    (hll : LeverList w ls) (hbits : LeverBits n ls enc) {o : Pos} {f : Nat → Bool}
    (himp : ImplementsAll w enc (obsAt w o) f) {j : Nat} (hj : j ∈ depBits n f) :
    ∃ ℓ ∈ ls, ∀ x, enc x ℓ = x.testBit j := by
  have hk : Closed w (fun _ => true) := fun _ _ _ => ⟨fun _ _ => rfl, fun _ _ _ _ => rfl⟩
  apply Classical.byContradiction
  intro hno
  simp only [depBits, List.mem_filter, List.mem_range, List.any_eq_true, bne_iff_ne, ne_eq] at hj
  obtain ⟨-, x, -, hx⟩ := hj
  apply hx
  apply indep_of_closed hk rfl himp
  intro p a hp _
  have hpl : p ∈ ls := hll.all p a hp
  obtain ⟨kp, -, hkp'⟩ := hbits p hpl
  by_cases hkj : kp = j
  · subst hkj
    exact absurd ⟨p, hpl, hkp'⟩ hno
  · rw [hkp', hkp', testBit_xor_pow hkj]

/-- **Pigeonhole**: when every bit below `n = |ls|` is read by a lever, two different
levers read different bits. -/
theorem bits_distinct {ls : List Pos} (hnd : ls.Nodup) {enc : Nat → Pos → Bool}
    (hcov : ∀ j < ls.length, ∃ ℓ ∈ ls, ∀ x, enc x ℓ = x.testBit j)
    {p q : Pos} (hp : p ∈ ls) (hq : q ∈ ls) (hpq : p ≠ q) {kp kq : Nat}
    (hkp : ∀ x, enc x p = x.testBit kp) (hkq : ∀ x, enc x q = x.testBit kq) : kp ≠ kq := by
  intro heq
  subst heq
  let n := ls.length
  let ℓ : Nat → Pos := fun j => if h : j < n then Classical.choose (hcov j h) else p
  have hℓ : ∀ j, j < n → ℓ j ∈ ls ∧ ∀ x, enc x (ℓ j) = x.testBit j := by
    intro j hj
    simp only [ℓ, hj, dite_true]
    exact Classical.choose_spec (hcov j hj)
  have hinj : ∀ a, a < n → ∀ b, b < n → ℓ a = ℓ b → a = b := by
    intro a ha b hb he
    have h1 := (hℓ a ha).2 (2 ^ a)
    have h2 := (hℓ b hb).2 (2 ^ a)
    rw [he, h2] at h1
    simp [Nat.testBit_two_pow] at h1
    omega
  have hnd' : ((List.range n).map ℓ).Nodup :=
    nodup_map_of_inj List.nodup_range fun a ha b hb he =>
      hinj a (List.mem_range.1 ha) b (List.mem_range.1 hb) he
  -- every lever is some `ℓ j`
  have hall : ∀ r ∈ ls, r ∈ (List.range n).map ℓ := by
    intro r hr
    apply Classical.byContradiction
    intro hnr
    have hsub : (List.range n).map ℓ ⊆ ls.erase r := by
      intro y hy
      obtain ⟨j, hj, rfl⟩ := List.mem_map.1 hy
      have hne : ℓ j ≠ r := fun h => hnr (h ▸ hy)
      exact (List.mem_erase_of_ne hne).2 (hℓ j (List.mem_range.1 hj)).1
    have hle := hnd'.length_le_of_subset hsub
    rw [List.length_map, List.length_range, List.length_erase_of_mem hr] at hle
    have : 0 < n := List.length_pos_of_mem hr
    omega
  have hbit : ∀ r ∈ ls, (∀ x, enc x r = x.testBit kp) → ∃ j < n, r = ℓ j ∧ j = kp := by
    intro r hr hkr
    obtain ⟨j, hj, hjr⟩ := List.mem_map.1 (hall r hr)
    have hj' := List.mem_range.1 hj
    refine ⟨j, hj', hjr.symm, ?_⟩
    have h1 := (hℓ j hj').2 (2 ^ j)
    rw [hjr, hkr] at h1
    simp [Nat.testBit_two_pow] at h1
    omega
  obtain ⟨j1, -, h1, e1⟩ := hbit p hp hkp
  obtain ⟨j2, -, h2, e2⟩ := hbit q hq hkq
  exact hpq (by rw [h1, h2, e1, e2])

section DriveSound2

variable {I : Instance} {w : World} {d : Dom}

theorem mem_of_lastCell {walks : List (List Pos)} {c : Pos}
    (h : walks.head?.bind List.getLast? = some c) : ∃ wk ∈ walks, c ∈ wk := by
  cases walks with
  | nil => simp at h
  | cons wk rest =>
    simp only [List.head?_cons, Option.bind_some] at h
    exact ⟨wk, List.mem_cons_self .., List.mem_of_getLast? h⟩

/-- **Soundness of the drive leaf.** -/
theorem xdrvOk_sound {l : Pos} {walks : List (List Pos)} {e : XEnd} (hreal : Realizes I w)
    (hx : DustExact w) (hext : Ext d w) (h : xdrvOk I d l walks e = true) : False := by
  simp only [xdrvOk, Bool.and_eq_true] at h
  obtain ⟨⟨hlm, hwalks⟩, hend⟩ := h
  obtain ⟨a, hl⟩ := switch_of_leverM hext hlm
  have hatt := hreal.2.2.1
  obtain ⟨-, -, -, -, -, ls, enc, outs, hll, hnd, hlen, hbits, hex, hmap, hout⟩ := hreal
  have hlmem : l ∈ ls := hll.all l a hl
  obtain ⟨kl, -, hkl⟩ := hbits l hlmem
  obtain ⟨st, hs⟩ := hex (2 ^ kl)
  have hsw : ∀ p b, w p = .switch b → st.lit p = enc (2 ^ kl) p := by
    intro p b hp
    have := hs p
    simp only [cellSettled, hp, beq_iff_eq] at this
    exact this
  have hon : st.lit l = true := by rw [hsw l a hl, hkl]; simp [Nat.testBit_two_pow]
  have hlit : ∀ wk ∈ walks, ∀ c ∈ wk, w c = .dust ∧ st.level c > 0 := fun wk hwk =>
    walk_lit hext hx hs hl hon (List.all_eq_true.1 hwalks wk hwk)
  cases hlc : walks.head?.bind List.getLast? with
  | none => rw [hlc] at hend; cases hend
  | some c =>
    rw [hlc] at hend
    obtain ⟨wk, hwk, hcw⟩ := mem_of_lastCell hlc
    obtain ⟨hcd, hcl⟩ := hlit wk hwk c hcw
    cases e with
    | lever q =>
      simp only [endOk, Bool.and_eq_true, bne_iff_ne, ne_eq] at hend
      obtain ⟨⟨⟨hql, hqm⟩, hn⟩, hrel⟩ := hend
      obtain ⟨b, hq⟩ := switch_of_leverM hext hqm
      obtain ⟨e', he', hce⟩ := List.any_eq_true.1 hn
      have hce' : c.step e' = q := beq_iff_eq.1 hce
      have hc_eq : c = q.step e'.opposite := by rw [← hce', Geo.step_opposite]
      have hfeed : feeds w q c .switch .dust = true := by
        simp only [feeds, hq, hcd, Block.isDust, Bool.true_and, List.any_eq_true,
          Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq]
        refine ⟨e'.opposite, mem_Dir6_all _, fun hdir => ?_, hc_eq⟩
        have := hatt.switch q b hq
        rw [← hdir, ← hc_eq, hcd] at this
        cases this
      have hdel := hx (enc (2 ^ kl)) st hs q c .switch hfeed hcl
      simp only [physDelivers] at hdel
      have hqmem : q ∈ ls := hll.all q b hq
      obtain ⟨kq, -, hkq⟩ := hbits q hqmem
      have hcov : ∀ j < ls.length, ∃ ℓ ∈ ls, ∀ x, enc x ℓ = x.testBit j := by
        intro j hj
        rw [hlen] at hj
        obtain ⟨f, hf, hjf⟩ := List.any_eq_true.1 (List.all_eq_true.1 hrel j (List.mem_range.2 hj))
        rw [← hmap] at hf
        obtain ⟨of, hof, rfl⟩ := List.mem_map.1 hf
        exact lever_cover (n := I.n) hll hbits (hout of hof).2 (List.elem_iff.1 hjf)
      have hne := bits_distinct hnd hcov hlmem hqmem (Ne.symm hql) hkl hkq
      rw [hsw q b hq, hkq, Nat.testBit_two_pow] at hdel
      simp only [decide_eq_true_eq] at hdel
      exact hne hdel
    | top q =>
      simp only [endOk] at hend
      cases ht : torchAt d q with
      | none => rw [ht] at hend; cases hend
      | some ta =>
        rw [ht] at hend
        simp only [Bool.and_eq_true, List.any_eq_true, List.elem_iff] at hend
        obtain ⟨hb, wk2, hwk2, hmem⟩ := hend
        have hq := torchAt_spec hext ht
        obtain ⟨e', he', hce⟩ := List.any_eq_true.1 hb
        have hfeed : feeds w q c .torch .dust = true := by
          simp only [feeds, hq, hcd, Block.isTorch, Block.isDust, Bool.true_and]
          exact List.any_eq_true.2 ⟨e', he', hce⟩
        have hdel := hx (enc (2 ^ kl)) st hs q c .torch hfeed hcl
        simp only [physDelivers] at hdel
        obtain ⟨htd, htl⟩ := hlit wk2 hwk2 ((q.step ta.dir).step .up) hmem
        have hS := hatt.torch q ta hq
        have hpow : blockPowered w st (q.step ta.dir) = true := by
          simp [blockPowered, dustPowered, hS, Block.isSolid, htd, Block.isDust, htl]
        have := hs q
        simp only [cellSettled, hq, hpow, Bool.not_true, beq_iff_eq] at this
        rw [this] at hdel; cases hdel
    | lev q =>
      simp only [endOk] at hend
      cases ht : torchAt d q with
      | none => rw [ht] at hend; cases hend
      | some ta =>
        cases hb' : switchAt d l with
        | none => rw [ht, hb'] at hend; cases hend
        | some lb =>
          rw [ht, hb'] at hend
          simp only [Bool.and_eq_true, beq_iff_eq] at hend
          obtain ⟨hb, hsup⟩ := hend
          have hq := torchAt_spec hext ht
          have hl' := switchAt_spec hext hb'
          obtain ⟨e', he', hce⟩ := List.any_eq_true.1 hb
          have hfeed : feeds w q c .torch .dust = true := by
            simp only [feeds, hq, hcd, Block.isTorch, Block.isDust, Bool.true_and]
            exact List.any_eq_true.2 ⟨e', he', hce⟩
          have hdel := hx (enc (2 ^ kl)) st hs q c .torch hfeed hcl
          simp only [physDelivers] at hdel
          have hS := hatt.torch q ta hq
          have hback : (q.step ta.dir).step lb.dir.opposite = l := by
            rw [← hsup, Geo.step_opposite]
          have hpow : blockPowered w st (q.step ta.dir) = true := by
            have hstr : strongPowered w st (q.step ta.dir) = true := by
              simp only [strongPowered, hS, Block.isSolid, Bool.true_and, Bool.or_eq_true,
                List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
              exact Or.inr ⟨lb, mem_Attach_all lb, by rw [hback, hl'], by rw [hback, hon]⟩
            simp [blockPowered, hstr]
          have := hs q
          simp only [cellSettled, hq, hpow, Bool.not_true, beq_iff_eq] at this
          rw [this] at hdel; cases hdel

end DriveSound2

/-! ## Trees -/

inductive T5 where
  | leaf (t : Tree)
  | quota (fuel : Nat)
  | sem (hints : List Hint)
  | comp (km : Nat) (hints : List Hint)
  | reach
  /-- The exact semantic leaf `xsemOk` (lever-vector number, state hint). -/
  | xsem (jh : Nat × Hint)
  /-- The exact closed-component leaf `xcompOk`. -/
  | xcomp (km : Nat) (jh : Nat × Hint)
  /-- The drive leaf `xdrvOk`. -/
  | xdrv (l : Pos) (walks : List (List Pos)) (e : XEnd)
  | fix (t : T5)
  | split (p : Pos) (m : Nat) (yes no : T5)
  | ref (i : Nat)
  deriving Repr, Inhabited

/-- The checker for one tree (`checkT4` without `mref`, plus the exact leaves). -/
def checkT5 (qp : Nat × Nat × Nat) (L : Array (List Nat)) (I : Instance) (b : Nat) :
    List Nat → T5 → Bool
  | a, .leaf t => checkL props I b a t
  | a, .quota fuel =>
    if fuel == qp.1 then quotaFast I b qp.2 (toDom I.box a) else quotaOk I b fuel (toDom I.box a)
  | a, .sem hints => semOk I b hints (toDom I.box a)
  | a, .comp km hints => compOk I hints (arrDom I.box a.toArray) km
  | a, .reach => reachOk I b (arrDom I.box a.toArray)
  | a, .xsem jh => xsemOk I b jh (toDom I.box a)
  | a, .xcomp km jh => xcompOk I jh (arrDom I.box a.toArray) km
  | a, .xdrv l walks e => xdrvOk I (arrDom I.box a.toArray) l walks e
  | a, .fix t =>
    let r := propagate I.box.sx I.box.sy I.box.sz a (fixFuel a.length)
    r.1 || checkT5 qp L I b r.2 t
  | a, .split p m yes no =>
    I.box.contains p &&
      (checkT5 qp L I b (narrow a (cellIdx I.box p) m) yes &&
        checkT5 qp L I b (narrow a (cellIdx I.box p) (allKinds ^^^ m)) no)
  | a, .ref i =>
    match L[i]? with
    | some c => subL a c
    | none => false

/-- Check the lemmas in order; each may refer to the earlier ones. -/
def runLemmas5 (qp : Nat × Nat × Nat) (I : Instance) (b : Nat) :
    Array (List Nat) → List (List Nat × T5) → Option (Array (List Nat))
  | acc, [] => some acc
  | acc, (c, t) :: rest =>
    if c.length == I.box.size && checkT5 qp acc I b c t then runLemmas5 qp I b (acc.push c) rest
    else none

/-- **The S5 checker**: the lemmas, then the root tree from `baseList`. -/
def checkS5 (I : Instance) (b : Nat) (lemmas : List (List Nat × T5)) (root : T5) : Bool :=
  let qp := (quotaFuel, quotaPre I quotaFuel)
  match runLemmas5 qp I b #[] lemmas with
  | some acc => checkT5 qp acc I b (baseList I.box) root
  | none => false

/-- An assignment no exact layout within `b` extends. -/
def RefutedX (I : Instance) (b : Nat) (c : List Nat) : Prop :=
  ∀ w, Realizes I w → DustExact w → blocks w I.box.cells ≤ b → ExtA I.box c w → False

section Sound5

variable {I : Instance} {b : Nat}

theorem checkT5_sound {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1)
    {L : Array (List Nat)} (hL : ∀ (i : Nat) c, L[i]? = some c → RefutedX I b c)
    {w : World} (hreal : Realizes I w) (hx : DustExact w) (hb : blocks w I.box.cells ≤ b) :
    ∀ (t : T5) (a : List Nat), checkT5 qp L I b a t = true → ExtA I.box a w →
      a.length = I.box.size → False := by
  intro t
  induction t with
  | leaf t =>
    intro a h hext hlen
    exact checkL_sound hreal hb t a h hext hlen
  | quota fuel =>
    intro a h hext hlen
    simp only [checkT5] at h
    split at h
    · rename_i hf
      simp only [beq_iff_eq] at hf
      rw [hqp, ← hf, quotaFast_eq] at h
      have := quota_sound hreal (ext_toDom hreal hext hlen) h
      omega
    · have := quota_sound hreal (ext_toDom hreal hext hlen) h
      omega
  | sem hints =>
    intro a h hext hlen
    exact semOk_sound hreal hb (ext_toDom hreal hext hlen) h
  | comp km hints =>
    intro a h hext hlen
    simp only [checkT5, arrDom_toArray] at h
    exact compOk_sound hreal (ext_toDom hreal hext hlen) h
  | reach =>
    intro a h hext hlen
    simp only [checkT5, arrDom_toArray] at h
    exact reachOk_sound hreal hb (ext_toDom hreal hext hlen) h
  | xsem jh =>
    intro a h hext hlen
    exact xsemOk_sound hreal hx hb (ext_toDom hreal hext hlen) h
  | xcomp km jh =>
    intro a h hext hlen
    simp only [checkT5, arrDom_toArray] at h
    exact xcompOk_sound hreal hx (ext_toDom hreal hext hlen) h
  | xdrv l walks e =>
    intro a h hext hlen
    simp only [checkT5, arrDom_toArray] at h
    exact xdrvOk_sound hreal hx (ext_toDom hreal hext hlen) h
  | fix t ih =>
    intro a h hext hlen
    obtain ⟨hd, he, hl⟩ := propagate_sound hreal hext hlen (fixFuel a.length)
    simp only [checkT5, hd, Bool.false_or] at h
    exact ih _ h he hl
  | split p m yes no ihy ihn =>
    intro a h hext hlen
    simp only [checkT5, Bool.and_eq_true] at h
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
  | ref i =>
    intro a h hext _
    simp only [checkT5] at h
    cases hc : L[i]? with
    | none => rw [hc] at h; cases h
    | some c =>
      rw [hc] at h
      exact hL i c hc w hreal hx hb (hext.sub h)

theorem runLemmas5_sound {qp : Nat × Nat × Nat} (hqp : qp.2 = quotaPre I qp.1) :
    ∀ (lemmas : List (List Nat × T5)) (acc out : Array (List Nat)),
    (∀ (i : Nat) c, acc[i]? = some c → RefutedX I b c) → runLemmas5 qp I b acc lemmas = some out →
    ∀ (i : Nat) c, out[i]? = some c → RefutedX I b c := by
  intro lemmas
  induction lemmas with
  | nil =>
    intro acc out hacc h
    simp only [runLemmas5, Option.some.injEq] at h
    subst h; exact hacc
  | cons lt rest ih =>
    obtain ⟨c, t⟩ := lt
    intro acc out hacc h
    simp only [runLemmas5] at h
    split at h
    · rename_i hok
      simp only [Bool.and_eq_true, beq_iff_eq] at hok
      apply ih (acc.push c) out _ h
      intro i c' hi
      rw [Array.getElem?_push] at hi
      split at hi
      · simp only [Option.some.injEq] at hi
        subst hi
        intro w hreal hx hb hext
        exact checkT5_sound hqp hacc hreal hx hb t c hok.2 hext hok.1
      · exact hacc i c' hi
    · cases h

/--
**Soundness of the S5 checker.** Accepted lemmas and root tree for instance `I` and
budget `b` show that no exact layout (realizing and `DustExact`) has at most `b` blocks.
-/
theorem checkS5_sound {lemmas : List (List Nat × T5)} {root : T5}
    (h : checkS5 I b lemmas root = true) : NoExactLayoutWithin I b := by
  rintro ⟨w, hreal, hx, hb⟩
  unfold checkS5 at h
  simp only at h
  split at h
  · rename_i out hrun
    have hout := runLemmas5_sound rfl lemmas #[] out (fun i c hi => by simp at hi) hrun
    exact checkT5_sound rfl hout hreal hx hb root _ h extA_base (by simp [baseList])
  · cases h

end Sound5

/-- **S5 tree + default-Φ witness ⇒ the default-Φ optimum.** A tree refuting exact
layouts of `ttInst bx n masks` within `b`, and a default-mode Φ witness with `b + 1`
blocks, give `PhiOpt Mode.formula … (b + 1)` for every flag setting. -/
theorem phiOpt_default_of_checkS5 {cfg : OrderConfig} (fl : PhiMirror.Flags) {bx : Box} {n : Nat}
    {masks : List Nat} {b : Nat} {lemmas : List (List Nat × T5)} {root : T5}
    (h : checkS5 (ttInst bx n masks) b lemmas root = true) {cells : List (Pos × Nat)}
    (hw : phiWitOk Mode.formula cfg bx n masks (b + 1) cells = true) :
    PhiOpt Mode.formula cfg fl bx n masks (b + 1) :=
  phiOpt_default_of_exact fl (checkS5_sound h) hw

/-! ## Examples (kernel evaluation) -/

/-- OR in a 1x3x2 box. -/
def or132 : Instance := ⟨⟨1, 3, 2⟩, 2, [fun x => x.testBit 0 || x.testBit 1]⟩

/-- Two floor levers on solids with a dust between them, on a solid: the merged-dust OR.
Not exact: with one lever on, the other feeds the lit dust without delivering. -/
def or132Cells : List Nat := [2, 2 ^ 12, 2, 4, 2, 2 ^ 12]

theorem or132_allRel : allRel or132 = true := by decide +kernel

theorem or132_xdrv :
    xdrvOk or132 (arrDom or132.box or132Cells.toArray) ⟨0, 0, 1⟩ [[⟨0, 1, 1⟩]] (.lever ⟨0, 2, 1⟩) = true := by
  decide +kernel

theorem or132_lemma :
    runLemmas5 (quotaFuel, quotaPre or132 quotaFuel) or132 6 #[]
      [(or132Cells, .xdrv ⟨0, 0, 1⟩ [[⟨0, 1, 1⟩]] (.lever ⟨0, 2, 1⟩))] = some #[or132Cells] := by
  decide +kernel

end RedstoneFormal.Search.Core
