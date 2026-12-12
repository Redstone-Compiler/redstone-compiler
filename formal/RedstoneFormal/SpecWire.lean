import RedstoneFormal.Spec
import RedstoneFormal.Domain.WireBound

/-!
# The wiring bound for `Spec` with pinned pins (`docs/wire_lower_bound.md`)

`Spec P I w` leaves the pins free: its pin rule `P` is a set of allowed cells
(`P.lever`, `P.out`), and the lever list, the bit each lever reads and the output cells are
existentially quantified. A pin rule can say "levers stand on these cells" but not "bit `k`'s
lever stands on this cell" or "output `j` is read on that cell". The wiring bound needs
exactly that, so this file fixes the witness:

**`SpecAt I lev out w`**: `w` is a combinational S0 layout in the box of `I` (the first three
fields of `Spec`), its levers are exactly `lev 0, …, lev (n-1)`, lever `lev k` shows bit `k`
of the input case (`pinEnc`), and output `j` is read at `out j` in every settled state.

* `SpecAt.spec`: `SpecAt I lev out ⊆ Spec anyPins I`. So every `Spec` lower bound (the static
  bound `blockBoundSupp`, search trees) holds for pinned layouts too, and the wiring bound
  below combines with them by `max`. (No sum is claimed: the cells of a chain can be the very
  levers, torches and supports the static bound counts.)
* `SpecAt.sconn`, `SpecAt.fconn`: if output `j` depends on bit `k` (`DependsOn`), `lev k` and
  `out j` are joined by a face chain of non-air cells (`SConn`: never two solid blocks in a
  row).
* `SpecAt.wire_dist`: then `dist1 (lev k) (out j) + 1 ≤ blocks`.
* `SpecAt.wire_span`: for terminals that are pins joined through dependencies (`DepConn`) or
  non-air face neighbours of such pins (their supports), the sum of the three extents plus
  one is at most the number of blocks (half-perimeter bound).
* `SpecAt.steiner`: the blocks contain a polycube through all those terminals.
* `SpecAtK I lev out ld od w`: `SpecAt` plus the mount side of pins (`mountDir`: a lever's
  attachment, the support side of an output's component). `SpecAtK ⊆ SpecAt`
  (`SpecAtK.specAt`), the mount cells are solid (`lever_mount_solid`, `out_mount_solid`), and
  `SpecAtK.wire_span_hub` / `steiner_hub` take the pins and their mount cells (`pinTerms`,
  a list that does not mention the layout) as terminals. `SpecAt` itself fixes no attachment,
  so over `SpecAt` only the pins are terminals. Instances with the real pin coordinates:
  `SpecWireInst.lean`.
* `Hub`, `SpecAt.wire_span_hub`: when one output depends on every input bit and every output
  on some bit, all pins (and their non-air face neighbours) are terminals. `fullAdder_hub`, `decoder_hub`,
  `adder2_hub`, `adder8_hub` check this for the real functions on explicit witness cases.
* `WireTight`: a five-block layout (lever, block, torch, block, torch: a torch staircase)
  that is a `SpecAt` member with `blocks = dist1 (lev 0) (out 0) + 1`. The bound
  `wire_dist` is attained, so no constant above 1 per unit of Manhattan distance holds.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Spec

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Lib RedstoneFormal.Search.LibPhi
open RedstoneFormal.Domain.Wire

/-! ## Pinned layouts -/

/-- The lever input of case `x` when bit `k`'s lever stands at `lev k`. -/
def pinEnc (n : Nat) (lev : Nat → Pos) (x : Nat) (p : Pos) : Bool :=
  (List.range n).any fun k => decide (p = lev k) && x.testBit k

/--
**`Spec` with the pins fixed.** The levers of `w` are exactly `lev 0, …, lev (I.n - 1)`
(distinct), lever `lev k` reads bit `k`, and output `j` is read at `out j`.
-/
structure SpecAt (I : Instance) (lev out : Nat → Pos) (w : World) : Prop where
  inBox : ∀ p, I.box.contains p = false → w p = .air
  support : Support w
  acyclic : ∃ stage, GateAcyclic w stage
  lever : ∀ k, k < I.n → ∃ a, w (lev k) = .switch a
  only : ∀ p a, w p = .switch a → ∃ k, k < I.n ∧ p = lev k
  inj : ∀ k k', k < I.n → k' < I.n → lev k = lev k' → k = k'
  out : ∀ j (hj : j < I.outs.length),
    OutCell w (out j) ∧ ImplementsAll w (pinEnc I.n lev) (obsAt w (out j)) (I.outs[j])

theorem pinEnc_lev {n : Nat} {lev : Nat → Pos}
    (hinj : ∀ k k', k < n → k' < n → lev k = lev k' → k = k') {k : Nat} (hk : k < n) (x : Nat) :
    pinEnc n lev x (lev k) = x.testBit k := by
  unfold pinEnc
  rw [Bool.eq_iff_iff]
  simp only [List.any_eq_true, List.mem_range, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨k', hk', he, hb⟩
    rw [hinj k k' hk hk' he]; exact hb
  · intro hb
    exact ⟨k, hk, rfl, hb⟩

section Pinned

variable {I : Instance} {lev out : Nat → Pos} {w : World}

theorem SpecAt.finite (h : SpecAt I lev out w) : FiniteWorld w I.box.cells := by
  intro p hp
  apply h.inBox
  cases hc : I.box.contains p
  · rfl
  · exact absurd (Box.mem_cells_of_contains hc) hp

theorem dustBased_of_support (hS : Support w) : DustBased w :=
  fun p hp hair => by have := hS.dust p hp; rw [hair] at this; cases this

/-- **Pinned layouts are `Spec` members** (for the loosest pin rule). -/
theorem SpecAt.spec (h : SpecAt I lev out w) : Spec anyPins I w := by
  have hfin := h.finite
  obtain ⟨stage, hga⟩ := h.acyclic
  have hst : ∀ input, Staged w input stage := staged_of_gateAcyclic h.support hfin hga
  refine ⟨h.inBox, h.support, ⟨stage, hga⟩, fun _ _ _ => rfl,
    (List.range I.n).map lev, pinEnc I.n lev,
    (List.finRange I.outs.length).map (fun j => (out j.val, I.outs[j])),
    LeverList.mk (fun p a hp => ?_) (fun p hp => ?_), ?_, by simp, fun p hp => ?_, ?_,
    fun x => settled_exists hfin (hst _), ?_, ?_⟩
  · obtain ⟨k, hk, rfl⟩ := h.only p a hp
    exact List.mem_map.2 ⟨k, List.mem_range.2 hk, rfl⟩
  · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
    exact h.lever k (List.mem_range.1 hk)
  · exact List.pairwise_map.2 (List.nodup_range.imp_of_mem fun hk hk' hne he =>
      hne (h.inj _ _ (List.mem_range.1 hk) (List.mem_range.1 hk') he))
  · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
    exact ⟨k, List.mem_range.1 hk, fun x => pinEnc_lev h.inj (List.mem_range.1 hk) x⟩
  · intro p hp q hq he
    obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hp
    obtain ⟨k', hk', rfl⟩ := List.mem_map.1 hq
    have hkn := List.mem_range.1 hk
    have hkn' := List.mem_range.1 hk'
    have hx : 2 ^ k < 2 ^ I.n := Nat.pow_lt_pow_right (by decide) hkn
    have := he _ hx
    rw [pinEnc_lev h.inj hkn, pinEnc_lev h.inj hkn', testBit_two_pow_eq, testBit_two_pow_eq] at this
    have hkk : k = k' := by simpa using this.symm
    rw [hkk]
  · simp only [List.map_map, Function.comp_def]
    exact (map_finRange_get I.outs id).trans (List.map_id _)
  · intro of hof
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hof
    exact ⟨(h.out j.val j.isLt).1, rfl, (h.out j.val j.isLt).2⟩

/-- The static support bound holds for pinned layouts. -/
theorem SpecAt.static_bound (h : SpecAt I lev out w) (hn : 1 ≤ I.n) (fuel : Nat) :
    blockBoundSupp I.n (outMasks I) fuel ≤ blocks w I.box.cells :=
  spec_static_bound h.spec hn fuel

/-- **Dependency ⇒ signal chain between the pins**: non-air cells, consecutive ones sharing a
face, never two solid blocks in a row. -/
theorem SpecAt.sconn (h : SpecAt I lev out w) {k j : Nat} (_hk : k < I.n)
    (hj : j < I.outs.length) (hdep : DependsOn (I.outs[j]) k) : SConn w (lev k) (out j) := by
  obtain ⟨stage, hga⟩ := h.acyclic
  have hst : Staged w (fun _ => false) stage := staged_of_gateAcyclic h.support h.finite hga _
  refine lever_sconn h.finite (dustBased_of_support h.support) hst (enc := pinEnc I.n lev)
    (fun p a hp hne => ?_) (h.out j hj).1 (h.out j hj).2 hdep
  obtain ⟨k', hk', rfl⟩ := h.only p a hp
  exact ⟨k', fun he => hne (by rw [he]), fun x => pinEnc_lev h.inj hk' x⟩

/-- **Dependency ⇒ face chain between the pins.** -/
theorem SpecAt.fconn (h : SpecAt I lev out w) {k j : Nat} (hk : k < I.n)
    (hj : j < I.outs.length) (hdep : DependsOn (I.outs[j]) k) : FConn w (lev k) (out j) :=
  (h.sconn hk hj hdep).fconn

theorem SpecAt.lever_ne_air (h : SpecAt I lev out w) {k : Nat} (hk : k < I.n) :
    w (lev k) ≠ .air := by
  obtain ⟨a, ha⟩ := h.lever k hk
  rw [ha]; exact fun h => by cases h

/-- **Wiring bound, one lever and one output**: `dist1 + 1 ≤ blocks`. -/
theorem SpecAt.wire_dist (h : SpecAt I lev out w) {k j : Nat} (hk : k < I.n)
    (hj : j < I.outs.length) (hdep : DependsOn (I.outs[j]) k) :
    dist1 (lev k) (out j) + 1 ≤ blocks w I.box.cells :=
  fconn_dist h.finite (h.lever_ne_air hk) (h.fconn hk hj hdep)

/-- Pins joined through dependencies: the closure of "output `j` depends on bit `k`". -/
inductive DepConn (I : Instance) (lev out : Nat → Pos) (p : Pos) : Pos → Prop
  | refl : DepConn I lev out p p
  | toOut {k j : Nat} (hk : k < I.n) (hj : j < I.outs.length) :
      DepConn I lev out p (lev k) → DependsOn (I.outs[j]) k → DepConn I lev out p (out j)
  | toLever {k j : Nat} (hk : k < I.n) (hj : j < I.outs.length) :
      DepConn I lev out p (out j) → DependsOn (I.outs[j]) k → DepConn I lev out p (lev k)

theorem SpecAt.fconn_of_depConn (h : SpecAt I lev out w) {p q : Pos}
    (hc : DepConn I lev out p q) : FConn w p q := by
  induction hc with
  | refl => exact .refl
  | toOut hk hj _ hdep ih => exact ih.trans (h.fconn hk hj hdep)
  | toLever hk hj _ hdep ih => exact ih.trans (h.fconn hk hj hdep).symm

/-- A terminal: a pin joined to `t0` through dependencies, or a non-air face neighbour of
one (the block a lever hangs on, the block under an output dust, …). -/
def Terminal (I : Instance) (lev out : Nat → Pos) (w : World) (t0 t : Pos) : Prop :=
  ∃ u, DepConn I lev out t0 u ∧ (t = u ∨ ∃ e : Dir6, t = u.step e ∧ w t ≠ .air)

theorem SpecAt.fconn_terminal (h : SpecAt I lev out w) {t0 t : Pos} (h0 : w t0 ≠ .air)
    (ht : Terminal I lev out w t0 t) : FConn w t0 t := by
  obtain ⟨u, hu, rfl | ⟨e, rfl, hne⟩⟩ := ht
  · exact h.fconn_of_depConn hu
  · have hfu := h.fconn_of_depConn hu
    have hua : w u ≠ .air := by
      cases hfu with
      | refl => exact h0
      | step _ l => exact l.2.1
    exact hfu.trans (fconn_step hua hne)

/--
**Half-perimeter wiring bound for pinned layouts.** For terminals joined to the non-air cell
`t0`, the x, y and z extents of any of them, plus one, are at most the number of blocks.
-/
theorem SpecAt.wire_span (h : SpecAt I lev out w) {t0 : Pos} (h0 : w t0 ≠ .air) {T : List Pos}
    (hT : ∀ t ∈ T, Terminal I lev out w t0 t) {p1 p2 p3 p4 p5 p6 : Pos} (h1 : p1 ∈ t0 :: T)
    (h2 : p2 ∈ t0 :: T) (h3 : p3 ∈ t0 :: T) (h4 : p4 ∈ t0 :: T) (h5 : p5 ∈ t0 :: T)
    (h6 : p6 ∈ t0 :: T) :
    (p1.x - p2.x).natAbs + (p3.y - p4.y).natAbs + (p5.z - p6.z).natAbs + 1 ≤
      blocks w I.box.cells :=
  fconn_span h.finite h0 (fun t ht => h.fconn_terminal h0 (hT t ht)) h1 h2 h3 h4 h5 h6

/-- **Steiner form for pinned layouts**: the blocks contain a polycube through the terminals. -/
theorem SpecAt.steiner (h : SpecAt I lev out w) {t0 : Pos} (h0 : w t0 ≠ .air) {T : List Pos}
    (hT : ∀ t ∈ T, Terminal I lev out w t0 t) :
    ∃ D, Poly D ∧ D.Nodup ∧ t0 ∈ D ∧ (∀ t ∈ T, t ∈ D) ∧ D.length ≤ blocks w I.box.cells :=
  steiner_bound h.finite h0 (fun t ht => h.fconn_terminal h0 (hT t ht))

/-! ## All pins in one component: the hub criterion -/

/-- A pin of the pinned interface: a lever or an output cell. -/
def Pin (I : Instance) (lev out : Nat → Pos) (t : Pos) : Prop :=
  (∃ k, k < I.n ∧ t = lev k) ∨ ∃ j, j < I.outs.length ∧ t = out j

/-- Output `jh` depends on every input bit, and every output depends on some input bit. Then
the dependency graph joins all pins. -/
def Hub (n : Nat) (outs : List (Nat → Bool)) (jh : Nat) : Prop :=
  0 < n ∧ (∃ f, outs[jh]? = some f ∧ ∀ k, k < n → DependsOn f k) ∧
    ∀ (j : Nat) (f : Nat → Bool), outs[j]? = some f → ∃ k, k < n ∧ DependsOn f k

/-- `Hub` checked on witnesses: `wall[k]` is a case in which flipping bit `k` changes output
`jh`; `wsome[j] = (k, x)` is a bit and a case in which flipping it changes output `j`. -/
def hubCheck (n : Nat) (outs : List (Nat → Bool)) (jh : Nat) (wall : List Nat)
    (wsome : List (Nat × Nat)) : Bool :=
  decide (0 < n) &&
  (match outs[jh]? with
   | some f => (List.range n).all fun k => f (wall.getD k 0) != f (wall.getD k 0 ^^^ 2 ^ k)
   | none => false) &&
  (List.range outs.length).all fun j =>
    match outs[j]? with
    | some f => decide ((wsome.getD j (0, 0)).1 < n) &&
        f (wsome.getD j (0, 0)).2 != f ((wsome.getD j (0, 0)).2 ^^^ 2 ^ (wsome.getD j (0, 0)).1)
    | none => false

theorem hub_of_check {n : Nat} {outs : List (Nat → Bool)} {jh : Nat} {wall : List Nat}
    {wsome : List (Nat × Nat)} (h : hubCheck n outs jh wall wsome = true) : Hub n outs jh := by
  simp only [hubCheck, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨hn, hall⟩, hsome⟩ := h
  refine ⟨hn, ?_, fun j f hf => ?_⟩
  · cases hf : outs[jh]? with
    | none => rw [hf] at hall; cases hall
    | some f =>
      rw [hf] at hall
      simp only [List.all_eq_true, List.mem_range] at hall
      exact ⟨f, rfl, fun k hk => dependsOn_of_flip (by simpa using hall k hk)⟩
  · obtain ⟨hj, -⟩ := List.getElem?_eq_some_iff.1 hf
    have := hsome j hj
    rw [hf] at this
    simp only [Bool.and_eq_true, decide_eq_true_eq] at this
    exact ⟨_, this.1, dependsOn_of_flip (by simpa using this.2)⟩

/-- Under the hub criterion every pin is joined to the first lever through dependencies. -/
theorem depConn_pin {jh : Nat} (hub : Hub I.n I.outs jh) {t : Pos} (ht : Pin I lev out t) :
    DepConn I lev out (lev 0) t := by
  obtain ⟨hn, ⟨f, hf, hall⟩, hsome⟩ := hub
  obtain ⟨hjh, rfl⟩ := List.getElem?_eq_some_iff.1 hf
  have hhub : DepConn I lev out (lev 0) (out jh) := .toOut hn hjh .refl (hall 0 hn)
  rcases ht with ⟨k, hk, rfl⟩ | ⟨j, hj, rfl⟩
  · exact .toLever hk hjh hhub (hall k hk)
  · obtain ⟨k, hk, hd⟩ := hsome j _ (List.getElem?_eq_getElem hj)
    exact .toOut hk hj (.toLever hk hjh hhub (hall k hk)) hd

/--
**Half-perimeter wiring bound over all pins.** Under the hub criterion, for terminals that
are pins or non-air face neighbours of pins, the three extents plus one are at most the
number of blocks.
-/
theorem SpecAt.wire_span_hub (h : SpecAt I lev out w) {jh : Nat} (hub : Hub I.n I.outs jh)
    {T : List Pos}
    (hT : ∀ t ∈ T, ∃ u, Pin I lev out u ∧ (t = u ∨ ∃ e : Dir6, t = u.step e ∧ w t ≠ .air))
    {p1 p2 p3 p4 p5 p6 : Pos} (h1 : p1 ∈ T) (h2 : p2 ∈ T) (h3 : p3 ∈ T) (h4 : p4 ∈ T)
    (h5 : p5 ∈ T) (h6 : p6 ∈ T) :
    (p1.x - p2.x).natAbs + (p3.y - p4.y).natAbs + (p5.z - p6.z).natAbs + 1 ≤
      blocks w I.box.cells :=
  h.wire_span (h.lever_ne_air hub.1)
    (fun t ht => let ⟨u, hu, hr⟩ := hT t ht; ⟨u, depConn_pin hub hu, hr⟩)
    (List.mem_cons_of_mem _ h1) (List.mem_cons_of_mem _ h2) (List.mem_cons_of_mem _ h3)
    (List.mem_cons_of_mem _ h4) (List.mem_cons_of_mem _ h5) (List.mem_cons_of_mem _ h6)

/-- **Steiner form over all pins** under the hub criterion. -/
theorem SpecAt.steiner_hub (h : SpecAt I lev out w) {jh : Nat} (hub : Hub I.n I.outs jh)
    {T : List Pos}
    (hT : ∀ t ∈ T, ∃ u, Pin I lev out u ∧ (t = u ∨ ∃ e : Dir6, t = u.step e ∧ w t ≠ .air)) :
    ∃ D, Poly D ∧ D.Nodup ∧ (∀ t ∈ T, t ∈ D) ∧ D.length ≤ blocks w I.box.cells := by
  obtain ⟨D, hD, hnd, -, hTD, hlen⟩ := h.steiner (h.lever_ne_air hub.1)
    (fun t ht => let ⟨u, hu, hr⟩ := hT t ht; ⟨u, depConn_pin hub hu, hr⟩)
  exact ⟨D, hD, hnd, hTD, hlen⟩

/-! ## Pins with a fixed mount side -/

/-- The side on which a component needs its supporting block: below for dust, repeaters and
floor torches or levers, the wall side for wall torches and levers. -/
def mountDir : Block → Option Dir6
  | .dust => some .down
  | .repeater _ => some .down
  | .torch a => some a.dir
  | .switch a => some a.dir
  | _ => none

/-- In a `Support` world the cell on a component's mount side is a solid block. -/
theorem mount_solid (hS : Support w) {p : Pos} {e : Dir6} (h : mountDir (w p) = some e) :
    (w (p.step e)).isSolid = true := by
  cases hb : w p with
  | air => rw [hb] at h; cases h
  | solid => rw [hb] at h; cases h
  | dust => rw [hb] at h; cases h; exact hS.dust p hb
  | torch a => rw [hb] at h; cases h; exact hS.torch p a hb
  | repeater d => rw [hb] at h; cases h; exact hS.repeater p d hb
  | switch a => rw [hb] at h; cases h; exact hS.switch p a hb

/--
**`SpecAt` with the mount side of some pins fixed.** `ld k = some e` says the lever of bit `k`
hangs on the cell toward `e` (its attachment), `od j = some e` that the component on output
cell `j` needs its support toward `e` (below for dust and repeaters, the attachment side for a
torch). `none` leaves the pin's attachment free. This is the part of the pinned contract of
`docs/real_circuit_lns.md` 10.1 (block kind and direction of every pin) that the wiring bound
uses.
-/
structure SpecAtK (I : Instance) (lev out : Nat → Pos) (ld od : Nat → Option Dir6)
    (w : World) : Prop where
  base : SpecAt I lev out w
  leverMount : ∀ k e, k < I.n → ld k = some e → mountDir (w (lev k)) = some e
  outMount : ∀ j e, j < I.outs.length → od j = some e → mountDir (w (out j)) = some e

variable {ld od : Nat → Option Dir6}

/-- `SpecAtK ⊆ SpecAt`. -/
theorem SpecAtK.specAt (h : SpecAtK I lev out ld od w) : SpecAt I lev out w := h.base

/-- `SpecAtK ⊆ Spec anyPins`. -/
theorem SpecAtK.spec (h : SpecAtK I lev out ld od w) : Spec anyPins I w := h.base.spec

/-- With no mount side fixed, `SpecAtK` is `SpecAt`. -/
theorem SpecAt.toK (h : SpecAt I lev out w) :
    SpecAtK I lev out (fun _ => none) (fun _ => none) w :=
  ⟨h, fun _ _ _ he => (nomatch he), fun _ _ _ he => (nomatch he)⟩

/-- The cell a lever with a fixed attachment hangs on is a solid block. -/
theorem SpecAtK.lever_mount_solid (h : SpecAtK I lev out ld od w) {k : Nat} {e : Dir6}
    (hk : k < I.n) (he : ld k = some e) : (w ((lev k).step e)).isSolid = true :=
  mount_solid h.base.support (h.leverMount k e hk he)

/-- The cell an output with a fixed mount side stands or hangs on is a solid block. -/
theorem SpecAtK.out_mount_solid (h : SpecAtK I lev out ld od w) {j : Nat} {e : Dir6}
    (hj : j < I.outs.length) (he : od j = some e) : (w ((out j).step e)).isSolid = true :=
  mount_solid h.base.support (h.outMount j e hj he)

/-- A pin cell and, when its mount side is fixed, the cell it stands or hangs on. -/
def pinCells (p : Pos) : Option Dir6 → List Pos
  | none => [p]
  | some e => [p, p.step e]

/-- The terminals of a pinned interface: every pin and every fixed mount cell. They depend
only on the interface, not on the layout. -/
def pinTerms (n m : Nat) (lev out : Nat → Pos) (ld od : Nat → Option Dir6) : List Pos :=
  (List.range n).flatMap (fun k => pinCells (lev k) (ld k)) ++
    (List.range m).flatMap (fun j => pinCells (out j) (od j))

/-- Every cell of `pinTerms` is a pin or a non-air face neighbour of a pin. -/
theorem SpecAtK.terminal (h : SpecAtK I lev out ld od w) {t : Pos}
    (ht : t ∈ pinTerms I.n I.outs.length lev out ld od) :
    ∃ u, Pin I lev out u ∧ (t = u ∨ ∃ e : Dir6, t = u.step e ∧ w t ≠ .air) := by
  have key : ∀ (u : Pos) (o : Option Dir6), Pin I lev out u →
      (∀ e, o = some e → (w (u.step e)).isSolid = true) → t ∈ pinCells u o →
      ∃ u, Pin I lev out u ∧ (t = u ∨ ∃ e : Dir6, t = u.step e ∧ w t ≠ .air) := by
    intro u o hu hs hmem
    cases o with
    | none => exact ⟨u, hu, .inl (List.mem_singleton.1 hmem)⟩
    | some e =>
      rcases List.mem_cons.1 hmem with rfl | hmem
      · exact ⟨_, hu, .inl rfl⟩
      · have ht := List.mem_singleton.1 hmem
        refine ⟨u, hu, .inr ⟨e, ht, ?_⟩⟩
        rw [ht]
        intro hair
        have hsol := hs e rfl
        rw [hair] at hsol
        cases hsol
  rcases List.mem_append.1 ht with ht | ht
  · obtain ⟨k, hk, hmem⟩ := List.mem_flatMap.1 ht
    have hk := List.mem_range.1 hk
    exact key _ _ (.inl ⟨k, hk, rfl⟩) (fun e he => h.lever_mount_solid hk he) hmem
  · obtain ⟨j, hj, hmem⟩ := List.mem_flatMap.1 ht
    have hj := List.mem_range.1 hj
    exact key _ _ (.inr ⟨j, hj, rfl⟩) (fun e he => h.out_mount_solid hj he) hmem

/--
**Half-perimeter wiring bound over the pins and their fixed mounts.** Under the hub criterion
the x, y and z extents of the interface's terminals (`pinTerms`: no reference to the layout),
plus one, are at most the number of blocks of every `SpecAtK` layout.
-/
theorem SpecAtK.wire_span_hub (h : SpecAtK I lev out ld od w) {jh : Nat}
    (hub : Hub I.n I.outs jh) {p1 p2 p3 p4 p5 p6 : Pos}
    (h1 : p1 ∈ pinTerms I.n I.outs.length lev out ld od)
    (h2 : p2 ∈ pinTerms I.n I.outs.length lev out ld od)
    (h3 : p3 ∈ pinTerms I.n I.outs.length lev out ld od)
    (h4 : p4 ∈ pinTerms I.n I.outs.length lev out ld od)
    (h5 : p5 ∈ pinTerms I.n I.outs.length lev out ld od)
    (h6 : p6 ∈ pinTerms I.n I.outs.length lev out ld od) :
    (p1.x - p2.x).natAbs + (p3.y - p4.y).natAbs + (p5.z - p6.z).natAbs + 1 ≤
      blocks w I.box.cells :=
  h.base.wire_span_hub hub (fun _ ht => h.terminal ht) h1 h2 h3 h4 h5 h6

/-- **Steiner form over the pins and their fixed mounts**: the blocks contain a polycube
through every cell of `pinTerms`. -/
theorem SpecAtK.steiner_hub (h : SpecAtK I lev out ld od w) {jh : Nat}
    (hub : Hub I.n I.outs jh) :
    ∃ D, Poly D ∧ D.Nodup ∧ (∀ t ∈ pinTerms I.n I.outs.length lev out ld od, t ∈ D) ∧
      D.length ≤ blocks w I.box.cells :=
  h.base.steiner_hub hub (fun _ ht => h.terminal ht)

end Pinned

/-! ## The real functions satisfy the hub criterion -/

/-- Full adder, inputs `a`, `b`, `cin` = bits 0, 1, 2; outputs `sum` (mask 150), `cout` (232). -/
theorem fullAdder_hub : Hub 3 ([150, 232].map (ttFn 3)) 0 :=
  hub_of_check (wall := [0, 0, 0]) (wsome := [(0, 0), (0, 2)]) (by decide)

/-- BCD to 7-segment decoder (`MASKS` of `examples/support/decoder_verify.rs`; cases 10–15
show nothing): the truth-table masks of `seg_0 … seg_6` over `digit_0 … digit_3`. -/
def decoderMasks : List Nat := [1005, 927, 1019, 877, 325, 881, 892]

theorem decoder_hub : Hub 4 (decoderMasks.map (ttFn 4)) 0 :=
  hub_of_check (wall := [0, 1, 0, 1])
    (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)

/-- Every decoder segment depends on every digit bit. -/
theorem decoder_full (j : Nat) (hj : j < 7) : Hub 4 (decoderMasks.map (ttFn 4)) j := by
  have hc : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 := by omega
  rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact hub_of_check (wall := [0, 1, 0, 1]) (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)
  · exact hub_of_check (wall := [4, 4, 1, 2]) (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)
  · exact hub_of_check (wall := [2, 0, 2, 3]) (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)
  · exact hub_of_check (wall := [0, 1, 0, 1]) (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)
  · exact hub_of_check (wall := [0, 4, 0, 2]) (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)
  · exact hub_of_check (wall := [0, 0, 1, 1]) (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)
  · exact hub_of_check (wall := [6, 0, 0, 0]) (wsome := [(0, 0), (0, 4), (0, 2), (0, 0), (0, 0), (0, 0), (0, 6)]) (by decide)

/-- The `n`-bit adder: `a_i` = bit `i`, `b_i` = bit `n + i`, outputs `sum_0 … sum_n`. -/
def adderOuts (n : Nat) : List (Nat → Bool) :=
  (List.range (n + 1)).map fun j x => ((x % 2 ^ n) + (x / 2 ^ n) % 2 ^ n).testBit j

/-- 2-bit adder: the carry `sum_2` depends on every input bit. -/
theorem adder2_hub : Hub 4 (adderOuts 2) 2 :=
  hub_of_check (wall := [12, 8, 3, 2]) (wsome := [(0, 0), (1, 0), (0, 12)]) (by decide)

/-- 8-bit adder: the carry `sum_8` depends on every input bit. -/
theorem adder8_hub : Hub 16 (adderOuts 8) 8 :=
  hub_of_check
    (wall := [65280, 65024, 64512, 63488, 61440, 57344, 49152, 32768, 255, 254, 252, 248, 240,
      224, 192, 128])
    (wsome := [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (0, 65280)])
    (by decide)

/-! ## The bound is attained: a torch staircase -/

namespace WireTight

def lev : Pos := ⟨0, 0, 0⟩
def b1 : Pos := ⟨1, 0, 0⟩
def t1 : Pos := ⟨1, 0, 1⟩
def b2 : Pos := ⟨1, 0, 2⟩
def t2 : Pos := ⟨2, 0, 2⟩

def cells : List Pos := [lev, b1, t1, b2, t2]

/-- A lever on the side of a block, a torch on it, a block above that torch and a torch on
that block's far side: the last torch repeats the lever, two steps east and two up. -/
def w : World := fun q =>
  if q = lev then .switch (.wall .east) else if q = b1 then .solid
  else if q = t1 then .torch .floor else if q = b2 then .solid
  else if q = t2 then .torch (.wall .west) else .air

def st (on : Bool) : State :=
  ⟨fun q => if q = lev then on else if q = t1 then !on else if q = t2 then on else false,
   fun _ => 0⟩

def stage : Pos → Nat := fun q => if q = t1 ∨ q = b2 then 1 else if q = t2 then 2 else 0

def box : Box := ⟨3, 1, 3⟩

/-- The identity on one input bit. -/
def inst : Instance := ⟨box, 1, [fun x => x.testBit 0]⟩

/-- Levers. -/
def isSw : Block → Bool
  | .switch _ => true
  | _ => false

theorem fin : FiniteWorld w cells := by
  intro p hp
  simp only [cells, List.mem_cons, List.not_mem_nil, or_false, not_or] at hp
  simp [w, hp]

theorem support : Support w := support_of_check fin (by decide)

theorem gateAcyclic : GateAcyclic w stage := gateAcyclic_of_check fin support (by decide)

theorem settled (on : Bool) : Settled w (st on) (fun _ => on) :=
  settled_of_settledOn fin (by cases on <;> decide)

theorem mem_cells {p : Pos} (h : w p ≠ .air) : p ∈ cells :=
  Classical.byContradiction fun hc => h (fin p hc)

/-- **The staircase is a pinned `Spec` member**: lever at `lev`, output at `t2`. -/
theorem specAt : SpecAt inst (fun _ => lev) (fun _ => t2) w := by
  have hst : ∀ input, Staged w input stage := staged_of_gateAcyclic support fin gateAcyclic
  have hsw : ∀ p a, w p = .switch a → p = lev := by
    intro p a hp
    have hall : ∀ q ∈ cells, q = lev ∨ isSw (w q) = false := by decide
    rcases hall p (mem_cells (by rw [hp]; exact fun h => by cases h)) with h | h
    · exact h
    · rw [hp] at h; cases h
  refine ⟨fun p hp => ?_, support, ⟨stage, gateAcyclic⟩, fun k _ => ⟨.wall .east, by decide⟩,
    fun p a hp => ⟨0, by decide, hsw p a hp⟩, fun k k' hk hk' _ => ?_, fun j hj => ?_⟩
  · apply Classical.byContradiction
    intro hne
    have hall : ∀ q ∈ cells, box.contains q = true := by decide
    rw [show inst.box = box from rfl, hall p (mem_cells hne)] at hp
    cases hp
  · have h1 : k = 0 := by have : inst.n = 1 := rfl; omega
    have h2 : k' = 0 := by have : inst.n = 1 := rfl; omega
    rw [h1, h2]
  · have hj0 : j = 0 := by have : inst.outs.length = 1 := rfl; omega
    subst hj0
    refine ⟨.inr (.inr ⟨.wall .west, by decide⟩), fun x => ?_⟩
    have hin : ∀ p a, w p = .switch a → (fun _ => x.testBit 0) p = pinEnc inst.n (fun _ => lev) x p := by
      intro p a hp
      rw [hsw p a hp]
      exact (pinEnc_lev (n := inst.n) (lev := fun _ => lev) (fun k k' hk hk' _ => by
        have : inst.n = 1 := rfl
        omega) (k := 0) (by decide) x).symm
    have hs0 := Wire.settled_input_congr hin (settled (x.testBit 0))
    refine ⟨⟨_, hs0⟩, fun s hs => ?_⟩
    obtain ⟨hga, _⟩ := settled_unique fin (hst _) hs hs0
    show obsAt w t2 s = x.testBit 0
    have hobs : obsAt w t2 s = s.lit t2 := by
      have : (w t2).isDust = false := by decide
      simp [obsAt, this]
    rw [hobs, hga t2 (by decide)]
    cases x.testBit 0 <;> decide

/-- **`wire_dist` is attained**: five blocks, and the lever and the output are four apart. -/
theorem tight_blocks : blocks w inst.box.cells = dist1 lev t2 + 1 := by decide

/-- The output depends on the only input bit. -/
theorem depends : DependsOn (inst.outs[0]) 0 :=
  ⟨0, 1, fun m hm => by
    cases m with
    | zero => exact absurd rfl hm
    | succ m => simp [Nat.testBit_succ], by decide⟩

end WireTight

end RedstoneFormal.Spec
