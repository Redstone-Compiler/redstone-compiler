import RedstoneFormal.GeoAgree
import RedstoneFormal.Uniqueness

/-!
# S-a: a solution of Φ decodes to a settled state

Φ gives every cell a Boolean power per case (`Powered[k, c]`), not a dust
level. `decodeState w lit` takes the lit bits from Φ and computes the dust
levels by breadth-first distance: `reach k c` says that dust `c` is at most `k`
dust steps from a directly driven dust cell, and the level is `15 - dist`.
These levels are dust-settled for *every* gate state (`decodeState_dustSettled`),
without any hypothesis.

`settled_of_phi` (S-a) then shows that the decoded state is settled when the
solution satisfies the electrical part of Φ (`PhiSA`), the mode grounds every
forward implication and the reverse one for repeater sinks (`ModeOK`), the
placement rules hold (`Support`), and every powered dust is within 15 cells
of its driver (`Reach15`). The geometry lemmas of `GeoAgree.lean` translate
each physical relation into an rsdsl `Feeds`.
-/

namespace RedstoneFormal.Geo

open Physics

/-! ## Dust levels from lit bits -/

section Levels

variable (w : World) (lit : Pos → Bool)

/-- `reach k c`: dust `c` is at most `k` dust steps from a directly driven dust cell. -/
def reach : Nat → Pos → Bool
  | 0, c => (w c).isDust && Dir6.all.any (drivesDust w ⟨lit, fun _ => 0⟩ c)
  | k + 1, c => reach k c || (dustNeighbors w c).any (reach k)

/-- The first `j ∈ [i, i + f)` with `P j`, or `i + f`. -/
def firstFrom (P : Nat → Bool) : Nat → Nat → Nat
  | i, 0 => i
  | i, f + 1 => if P i then i else firstFrom P (i + 1) f

/-- Distance to a driven dust cell, capped at 15. -/
def dist (c : Pos) : Nat := firstFrom (fun k => reach w lit k c) 0 15

/-- The dust level Φ's lit bits imply: `15 - dist` on dust, `0` elsewhere. -/
def level (c : Pos) : Nat := if (w c).isDust then 15 - dist w lit c else 0

/-- `decode` on states: lit bits from Φ, dust levels by distance. -/
def decodeState : State := ⟨lit, level w lit⟩

end Levels

theorem firstFrom_spec (P : Nat → Bool) : ∀ f i,
    i ≤ firstFrom P i f ∧ firstFrom P i f ≤ i + f ∧
      (∀ j, i ≤ j → j < firstFrom P i f → P j = false) ∧
      (firstFrom P i f < i + f → P (firstFrom P i f) = true) := by
  intro f
  induction f with
  | zero => intro i; simp [firstFrom]; intro j h1 h2; omega
  | succ f ih =>
    intro i
    simp only [firstFrom]
    split
    next hp => exact ⟨Nat.le_refl _, by omega, fun j h1 h2 => by omega, fun _ => hp⟩
    next hp =>
      obtain ⟨h1, h2, h3, h4⟩ := ih (i + 1)
      refine ⟨by omega, by omega, fun j hj1 hj2 => ?_, fun h => h4 (by omega)⟩
      rcases Nat.eq_or_lt_of_le hj1 with rfl | hj
      · simpa using hp
      · exact h3 j (by omega) hj2

section LevelLemmas

variable {w : World} {lit : Pos → Bool}

theorem reach_mono {k l : Nat} (hkl : k ≤ l) {c : Pos} (h : reach w lit k c = true) :
    reach w lit l c = true := by
  induction l with
  | zero => rwa [Nat.le_zero.1 hkl] at h
  | succ l ih =>
    rcases Nat.eq_or_lt_of_le hkl with rfl | hlt
    · exact h
    · simp [reach, ih (by omega)]

theorem dist_le (c : Pos) : dist w lit c ≤ 15 := (firstFrom_spec _ 15 0).2.1

theorem reach_of_lt_dist {c : Pos} {j : Nat} (hj : j < dist w lit c) :
    reach w lit j c = false := (firstFrom_spec _ 15 0).2.2.1 j (Nat.zero_le _) hj

theorem reach_dist {c : Pos} (h : dist w lit c < 15) : reach w lit (dist w lit c) c = true :=
  (firstFrom_spec (fun k => reach w lit k c) 15 0).2.2.2 h

theorem dist_le_of_reach {c : Pos} {j : Nat} (h : reach w lit j c = true) :
    dist w lit c ≤ j := by
  by_cases hj : j < dist w lit c
  · rw [reach_of_lt_dist hj] at h; exact absurd h (by simp)
  · omega

theorem drivesDust_level (st : State) (c : Pos) (e : Dir6) :
    drivesDust w st c e = drivesDust w ⟨st.lit, fun _ => 0⟩ c e := rfl

theorem foldl_max_le {α : Type} (f : α → Nat) (l : List α) (B : Nat) (h0 : 0 ≤ B)
    (h : ∀ y ∈ l, f y ≤ B) : l.foldl (fun m y => max m (f y)) 0 ≤ B := by
  rcases foldl_max_witness f l 0 with h1 | ⟨y, hy, h2⟩
  · omega
  · rw [← h2]; exact h y hy

/-- The distance levels are dust-settled, whatever the gate outputs. -/
theorem decodeState_dustSettled : DustSettled w (decodeState w lit) := by
  intro c hc
  have hlev : (decodeState w lit).level c = 15 - dist w lit c := by
    simp [decodeState, level, hc]
  rw [hlev]
  unfold dustTarget
  have hnb : ∀ n ∈ dustNeighbors w c, (decodeState w lit).level n = 15 - dist w lit n := by
    intro n hn
    have := mem_dustNeighbors_isDust hn
    simp [decodeState, level, this]
  have hdd : Dir6.all.any (drivesDust w (decodeState w lit) c) =
      Dir6.all.any (drivesDust w ⟨lit, fun _ => 0⟩ c) := rfl
  by_cases hd : Dir6.all.any (drivesDust w (decodeState w lit) c) = true
  · simp only [hd, ite_true]
    have h0 : reach w lit 0 c = true := by
      simp only [reach, hc, Bool.true_and]
      rw [← hdd]; exact hd
    have := dist_le_of_reach h0
    omega
  · have hd' : Dir6.all.any (drivesDust w (decodeState w lit) c) = false := by simpa using hd
    simp only [hd', Bool.false_eq_true, ite_false]
    have h0 : reach w lit 0 c = false := by
      simp only [reach, hc, Bool.true_and]
      rw [← hdd]; simpa using hd
    apply Nat.le_antisymm
    · -- the nearest neighbour gives the level
      by_cases hm : dist w lit c < 15
      · have hr := reach_dist hm
        have hpos : dist w lit c ≠ 0 := by
          intro h; rw [h] at hr; rw [hr] at h0; exact absurd h0 (by simp)
        obtain ⟨k, hk⟩ : ∃ k, dist w lit c = k + 1 := ⟨dist w lit c - 1, by omega⟩
        rw [hk] at hr
        simp only [reach, Bool.or_eq_true, List.any_eq_true] at hr
        rcases hr with hr | ⟨n, hn, hr⟩
        · have := reach_of_lt_dist (w := w) (lit := lit) (c := c) (j := k) (by omega)
          rw [hr] at this; exact absurd this (by simp)
        · have hle := le_foldl_max (fun n => (decodeState w lit).level n - 1) hn 0
          have hdn := dist_le_of_reach hr
          rw [hnb n hn] at hle
          omega
      · omega
    · apply foldl_max_le _ _ _ (Nat.zero_le _)
      intro n hn
      rw [hnb n hn]
      by_cases hm : dist w lit n < 15
      · have hr := reach_dist hm
        have hc' : reach w lit (dist w lit n + 1) c = true := by
          simp only [reach, Bool.or_eq_true, List.any_eq_true]
          exact Or.inr ⟨n, hn, hr⟩
        have := dist_le_of_reach hc'
        omega
      · omega

end LevelLemmas

/-! ## The hypotheses of S-a -/

variable {Case : Type}

/-- The mode grounds every forward implication and the reverse one for repeater sinks. -/
def ModeOK (m : Mode) : Prop :=
  (∀ f j, m.forward f j = true) ∧ ∀ f, m.reverse f .repeater = true

theorem modeOK_formula : ModeOK Mode.formula := ⟨fun _ _ => rfl, fun _ => rfl⟩

theorem modeOK_mergedDust : ModeOK Mode.mergedDust := ⟨fun _ _ => rfl, fun _ => rfl⟩

/--
The electrical part of Φ that S-a reads, over the geometric relations:

* `sound`: rule "건전성" (per case, no state cuts),
* `torch`: rule "토치는 받침 블록의 반대" (per case),
* `solidCovered`: rule "켜진 것은 켜진 원천이 있어야 함", block part, without case
  ranks; `Contrib ⇒ Feeds` (rule "정당화") turns the contribution into a relation,
* `repeaterCovered`: the wire part of the same rule, "a repeater that is not
  `Unpowered` has a contribution", combined with `Unpowered ⇒ off in every
  case` (`UnpoweredOff`, from `unpowered(u)` meaning `on(u, k)` is false).
-/
structure PhiSA (m : Mode) (w : World) (pw : Case → Pos → Bool) : Prop where
  sound : (toElectrical w pw).Soundness m
  torch : TorchRule (toElectrical w pw) (torchesOf w)
  solidCovered : ∀ q b, w b = .solid → pw q b = true →
    ∃ s f, feeds w s b f .solid = true ∧ pw q s = true
  repeaterCovered : ∀ q r d, w r = .repeater d → pw q r = true →
    ∃ s f, feeds w s r f .repeater = true

/-- Every dust that Φ powers is within 15 dust cells of a direct driver. -/
def Reach15 (w : World) (pw : Case → Pos → Bool) : Prop :=
  ∀ q c, w c = .dust → pw q c = true → reach w (pw q) 14 c = true

/-! ## Reading Φ along one relation -/

section Read

variable {m : Mode} {w : World} {pw : Case → Pos → Bool}

theorem phi_forward (hm : ModeOK m) (hΦ : PhiSA m w pw) {q : Case} {s t : Pos} {f : Source}
    {j : Sink} (hfeed : feeds w s t f j = true)
    (hdel : (if f = .solid ∧ j = .dust then strong w (pw q) s else pw q s) = true) :
    pw q t = true := by
  have h := (hΦ.sound ⟨s, t, f, j⟩ q hfeed (fun h => h.2)).1 (hm.1 f j)
  apply h
  simp only [Electrical.delivered, toElectrical]
  split <;> simp_all

theorem phi_reverse (hm : ModeOK m) (hΦ : PhiSA m w pw) {q : Case} {s t : Pos} {f : Source}
    (hfeed : feeds w s t f .repeater = true) (ht : pw q t = true) : pw q s = true := by
  have h := (hΦ.sound ⟨s, t, f, .repeater⟩ q hfeed (fun h => h.2)).2 (hm.2 f) ht
  simpa [Electrical.delivered, toElectrical] using h

theorem feeds_dust_src {s t : Pos} {j : Sink} (h : feeds w s t .dust j = true) :
    w s = .dust := by
  cases j <;> simp only [feeds, Bool.and_eq_true] at h
  · exact isDust_iff.1 h.1.1
  · exact isDust_iff.1 h.1
  · exact isDust_iff.1 h.1

theorem feeds_solid_src {s t : Pos} {j : Sink} (h : feeds w s t .solid j = true) :
    w s = .solid := by
  cases j <;> simp only [feeds, hard, Bool.and_eq_true] at h
  · exact isSolid_iff.1 h.1.1.1
  · exact isSolid_iff.1 h.1
  · exact absurd h (by simp)

end Read

/-! ## S-a -/

section SA

variable {m : Mode} {w : World} {pw : Case → Pos → Bool}

/-- Distance levels are positive only on dust that Φ powers. -/
theorem reach_sound (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw) (q : Case) :
    ∀ k c, w c = .dust → reach w (pw q) k c = true → pw q c = true := by
  intro k
  induction k with
  | zero =>
    intro c hc h
    simp only [reach, Bool.and_eq_true, List.any_eq_true] at h
    obtain ⟨-, e, -, he⟩ := h
    obtain ⟨f, hf, hfeed, hdel⟩ := (drivesDust_iff hS hc e).1 he
    apply phi_forward hm hΦ hfeed
    cases f with
    | solid => simp only [physDelivers] at hdel; simp only [and_self, ite_true]; exact hdel
    | _ => simp_all [physDelivers]
  | succ k ih =>
    intro c hc h
    simp only [reach, Bool.or_eq_true, List.any_eq_true] at h
    rcases h with h | ⟨n, hn, h⟩
    · exact ih c hc h
    · have hnd := isDust_iff.1 (mem_dustNeighbors_isDust hn)
      have hfeed := (dustNeighbors_iff hS hc n).1 hn
      exact phi_forward hm hΦ hfeed (by simpa using ih n hnd h)

theorem level_pos_iff (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw) (h15 : Reach15 w pw)
    (q : Case) {c : Pos} (hc : w c = .dust) :
    (decodeState w (pw q)).level c > 0 ↔ pw q c = true := by
  have hlev : (decodeState w (pw q)).level c = 15 - dist w (pw q) c := by
    simp [decodeState, level, hc, Block.isDust]
  rw [hlev]
  constructor
  · intro h
    exact reach_sound hS hm hΦ q _ c hc (reach_dist (by omega))
  · intro h
    have := dist_le_of_reach (h15 q c hc h)
    omega

theorem solid_iff (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw) (h15 : Reach15 w pw)
    (q : Case) {b : Pos} (hb : w b = .solid) :
    blockPowered w (decodeState w (pw q)) b = true ↔ pw q b = true := by
  rw [blockPowered_iff hb]
  constructor
  · rintro ⟨s, f, hfeed, hdel⟩
    apply phi_forward hm hΦ hfeed
    cases f with
    | dust =>
      have hs := feeds_dust_src hfeed
      simp only [physDelivers, decide_eq_true_eq] at hdel
      simpa using (level_pos_iff hS hm hΦ h15 q hs).1 hdel
    | solid => simp [feeds] at hfeed
    | _ => simpa [physDelivers, decodeState] using hdel
  · intro h
    obtain ⟨s, f, hfeed, hs⟩ := hΦ.solidCovered q b hb h
    refine ⟨s, f, hfeed, ?_⟩
    cases f with
    | dust =>
      have hsd := feeds_dust_src hfeed
      simpa [physDelivers] using (level_pos_iff hS hm hΦ h15 q hsd).2 hs
    | solid => simp [feeds] at hfeed
    | _ => simpa [physDelivers, decodeState] using hs

theorem repeater_iff (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw) (h15 : Reach15 w pw)
    (q : Case) {r : Pos} {d : Dir4} (hr : w r = .repeater d) :
    repeaterInput w (decodeState w (pw q)) r d = true ↔ pw q r = true := by
  rw [repeaterInput_iff hS hr]
  constructor
  · rintro ⟨s, f, hfeed, hdel⟩
    apply phi_forward hm hΦ hfeed
    cases f with
    | dust =>
      have hs := feeds_dust_src hfeed
      simp only [physDelivers, decide_eq_true_eq] at hdel
      simpa using (level_pos_iff hS hm hΦ h15 q hs).1 hdel
    | solid =>
      have hs := feeds_solid_src hfeed
      simp only [physDelivers] at hdel
      simpa using (solid_iff hS hm hΦ h15 q hs).1 hdel
    | _ => simpa [physDelivers, decodeState] using hdel
  · intro h
    obtain ⟨s, f, hfeed⟩ := hΦ.repeaterCovered q r d hr h
    have hs := phi_reverse hm hΦ hfeed h
    refine ⟨s, f, hfeed, ?_⟩
    cases f with
    | dust =>
      have hsd := feeds_dust_src hfeed
      simpa [physDelivers] using (level_pos_iff hS hm hΦ h15 q hsd).2 hs
    | solid =>
      have hsd := feeds_solid_src hfeed
      simpa [physDelivers] using (solid_iff hS hm hΦ h15 q hsd).2 hs
    | _ => simpa [physDelivers, decodeState] using hs

/--
**S-a (fixed point).** A solution of the electrical part of Φ, in a mode that
grounds the forward implications and the repeater reverse ones, with the
placement rules and `Reach15`, decodes to a settled state for every case:
gates show `Powered[q, ·]`, dust has the distance levels, and levers read
their own power bit.
-/
theorem settled_of_phi (hS : Support w) (hm : ModeOK m) (hΦ : PhiSA m w pw)
    (h15 : Reach15 w pw) (q : Case) :
    Settled w (decodeState w (pw q)) (pw q) := by
  refine settled_iff.2 ⟨fun p => ?_, decodeState_dustSettled⟩
  unfold gateTarget
  split
  next a hp => rfl
  next a hp =>
    have hsup := hS.torch p a hp
    have ht := hΦ.torch p q (by simp [torchesOf, hp, Block.isTorch])
    simp only [toElectrical, torchesOf, hp] at ht
    have hsol := solid_iff hS hm hΦ h15 q (isSolid_iff.1 hsup)
    simp only [decodeState] at hsol ⊢
    cases hpq : pw q p <;> cases hsq : pw q (p.step a.dir) <;> simp_all
  next d hp =>
    have := repeater_iff hS hm hΦ h15 q hp
    simp only [decodeState] at this ⊢
    cases hpq : pw q p <;> simp_all
  next => rfl

/-- Levers that read only their own class agree with `in(q)` on every lever. -/
theorem settled_input_congr {w : World} {st : State} {i j : Pos → Bool}
    (hij : ∀ p a, w p = .switch a → i p = j p) (h : Settled w st i) : Settled w st j := by
  intro p
  have hp := h p
  unfold cellSettled at hp ⊢
  split
  next a heq => rw [heq] at hp; simpa [hij p a heq] using hp
  all_goals (rename_i heq; first | rw [heq] at hp; exact hp | simp_all)

/--
**S-a for a Kind assignment.** `κ` decodes to `decode κ`; rule "스위치는 자기
입력 신호만 실음" gives `Powered[q, c] = on(k, q)` on a `Switch(a, k)`, so the
settled state is the one for the input `in(q)`.
-/
theorem settled_of_phi_kind {Class : Type} {κ : Pos → Kind Class} {on : Class → Case → Bool}
    (hS : Support (decode κ)) (hm : ModeOK m) (hΦ : PhiSA m (decode κ) pw)
    (h15 : Reach15 (decode κ) pw)
    (hsw : ∀ q c a k, κ c = .switch a k → pw q c = on k q) (q : Case) :
    Settled (decode κ) (decodeState (decode κ) (pw q)) (inputOf κ on q) := by
  apply settled_input_congr _ (settled_of_phi hS hm hΦ h15 q)
  intro p a hp
  unfold decode at hp
  unfold inputOf
  cases hk : κ p with
  | switch b k => exact hsw q p b k hk
  | _ => rw [hk] at hp; simp [decodeKind] at hp

end SA

end RedstoneFormal.Geo
