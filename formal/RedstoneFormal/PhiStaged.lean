import RedstoneFormal.SettledA
import RedstoneFormal.Convergence

/-!
# Φ ⇒ `Staged`, and G1 for Exact solutions

`Staged` (in `Uniqueness.lean`) asks that a gate's target depend only on gates
of strictly lower stage. Every physical relation a target reads is an rsdsl
`Feeds` (`GeoAgree.lean`), so it is enough that `Stage` respects *every* feed
(`FeedsStaged`) and every torch support (`TorchStaged`). That is rule
"타이밍: 모든 전원 관계가 도착 시각 순서를 지킴" (`timing = true`) together with
rule "토치는 …받침보다 높은 단계" and the timing rule's torch clause.

Without `timing`, rule "정당화" orders only the chosen contributions
(`Contrib`), and `PhiExamples.lean` shows a solution for which no stage
function makes the world `Staged` (a repeater ring with two settled states).
-/

namespace RedstoneFormal.Geo

open Physics

/-- Rule "타이밍: 모든 전원 관계…": `Stage` never decreases along a feed, strictly into repeaters. -/
def FeedsStaged (w : World) (stage : Pos → Nat) : Prop :=
  ∀ s t f j, feeds w s t f j = true → stage s ≤ stage t ∧ (j = .repeater → stage s < stage t)

/-- `Stage[support] < Stage[c]` for every torch (rsdsl torch rule and the timing rule's torch clause). -/
def TorchStaged (w : World) (stage : Pos → Nat) : Prop :=
  ∀ t a, w t = .torch a → stage (t.step a.dir) < stage t

section Agree

variable {w : World} {stage : Pos → Nat} {σ : Nat} {a b : State}

/-- The gates below stage `σ` agree. -/
def GatesBelow (w : World) (stage : Pos → Nat) (σ : Nat) (a b : State) : Prop :=
  ∀ h, isGate w h = true → stage h < σ → a.lit h = b.lit h

/-- The dust below stage `σ` agrees. -/
def DustBelow (w : World) (stage : Pos → Nat) (σ : Nat) (a b : State) : Prop :=
  ∀ c, w c = .dust → stage c < σ → a.level c = b.level c

theorem bool_eq_of_iff {x y : Bool} {P Q : Prop} (hx : x = true ↔ P) (hy : y = true ↔ Q)
    (h : P ↔ Q) : x = y := by
  cases x <;> cases y <;> simp_all

theorem isGate_of_feeds {s t : Pos} {f : Source} {j : Sink} (h : feeds w s t f j = true)
    (hf : f = .torch ∨ f = .repeater ∨ f = .switch) : isGate w s = true := by
  rcases hf with rfl | rfl | rfl
  · have ht : (w s).isTorch = true := by
      cases j <;> simp only [feeds, Bool.and_eq_true] at h
      · exact h.1.1
      · exact h.1
      · exact h.1.1
    obtain ⟨a, ha⟩ := isTorch_iff.1 ht
    simp [isGate, ha]
  · simp only [feeds] at h; split at h <;> simp_all [isGate]
  · simp only [feeds] at h; split at h <;> simp_all [isGate]

/-- What a gate-kind source delivers agrees below `σ`. -/
theorem lit_agree (hG : GatesBelow w stage σ a b) {s t : Pos} {f : Source} {j : Sink}
    (h : feeds w s t f j = true) (hf : f = .torch ∨ f = .repeater ∨ f = .switch)
    (hs : stage s < σ) : a.lit s = b.lit s :=
  hG s (isGate_of_feeds h hf) hs

theorem strongPowered_iff {st : State} {n : Pos} (hn : w n = .solid) :
    strongPowered w st n = true ↔
      ∃ s f, (f = .torch ∨ f = .repeater ∨ f = .switch) ∧ feeds w s n f .solid = true ∧
        st.lit s = true := by
  constructor
  · intro h
    simp only [strongPowered, hn, Block.isSolid, Bool.true_and, Bool.or_eq_true,
      Bool.and_eq_true, List.any_eq_true] at h
    rcases h with (⟨ht, hl⟩ | ⟨d, -, hr, hl⟩) | ⟨a, -, hsw, hl⟩
    · refine ⟨n.step .down, .torch, by simp, ?_, hl⟩
      simp [feeds, ht, hn, Block.isSolid, step_down_up]
    · refine ⟨n.step4 d, .repeater, by simp, ?_, hl⟩
      rw [block_beq] at hr
      simp only [feeds, hr, hn, Block.isSolid, Bool.and_true, beq_pos]
      exact step4_back rfl
    · refine ⟨n.step a.dir.opposite, .switch, by simp, ?_, hl⟩
      rw [block_beq] at hsw
      simp only [feeds, hsw, beq_pos]
      have := step_opposite n a.dir.opposite
      rw [Dir6.opposite_opposite] at this
      exact this.symm
  · rintro ⟨s, f, hf, hfeed, hl⟩
    simp only [strongPowered, hn, Block.isSolid, Bool.true_and, Bool.or_eq_true,
      Bool.and_eq_true, List.any_eq_true]
    rcases hf with rfl | rfl | rfl
    · simp only [feeds, Bool.and_eq_true, beq_pos] at hfeed
      obtain ⟨⟨ht, h⟩, -⟩ := hfeed
      subst h
      rw [step_up_down]
      exact Or.inl (Or.inl ⟨ht, hl⟩)
    · simp only [feeds] at hfeed
      split at hfeed
      next d hr =>
        simp only [Bool.and_eq_true, beq_pos] at hfeed
        have hs := step4_back hfeed.1
        rw [Dir4.opposite_opposite] at hs
        subst hs
        exact Or.inl (Or.inr ⟨d, mem_Dir4_all _, by simp [hr], hl⟩)
      next => simp at hfeed
    · simp only [feeds] at hfeed
      split at hfeed
      next a hsw =>
        rw [beq_pos] at hfeed
        subst hfeed
        refine Or.inr ⟨a, mem_Attach_all a, ?_, ?_⟩
        · rw [step_opposite]; simp [hsw]
        · rw [step_opposite]; exact hl
      next => simp at hfeed

theorem source_cases (f : Source) :
    f = .dust ∨ f = .solid ∨ (f = .torch ∨ f = .repeater ∨ f = .switch) := by
  cases f <;> simp

variable (hS : Support w) (hF : FeedsStaged w stage)
include hS hF

omit hS in

theorem strong_agree (hG : GatesBelow w stage σ a b) {n : Pos} (hn : w n = .solid)
    (hσ : stage n < σ) : strongPowered w a n = strongPowered w b n := by
  apply bool_eq_of_iff (strongPowered_iff hn) (strongPowered_iff hn)
  constructor <;> rintro ⟨s, f, hf, hfeed, hl⟩ <;> refine ⟨s, f, hf, hfeed, ?_⟩
  · rw [← lit_agree hG hfeed hf (Nat.lt_of_le_of_lt (hF _ _ _ _ hfeed).1 hσ)]; exact hl
  · rw [lit_agree hG hfeed hf (Nat.lt_of_le_of_lt (hF _ _ _ _ hfeed).1 hσ)]; exact hl

omit hS in
theorem block_agree (hG : GatesBelow w stage σ a b) (hD : DustBelow w stage σ a b) {n : Pos}
    (hn : w n = .solid) (hσ : stage n < σ) : blockPowered w a n = blockPowered w b n := by
  apply bool_eq_of_iff (blockPowered_iff hn) (blockPowered_iff hn)
  have key : ∀ s f, feeds w s n f .solid = true →
      physDelivers w a s f .solid = physDelivers w b s f .solid := by
    intro s f hfeed
    have hs : stage s < σ := Nat.lt_of_le_of_lt (hF _ _ _ _ hfeed).1 hσ
    rcases source_cases f with rfl | rfl | hf
    · simp only [physDelivers, hD s (feeds_dust_src hfeed) hs]
    · simp [feeds] at hfeed
    · rcases hf with rfl | rfl | rfl <;>
        simp only [physDelivers, lit_agree hG hfeed (by simp) hs]
  constructor <;> rintro ⟨s, f, hfeed, hl⟩ <;> refine ⟨s, f, hfeed, ?_⟩
  · rw [← key s f hfeed]; exact hl
  · rw [key s f hfeed]; exact hl

theorem drives_agree (hG : GatesBelow w stage σ a b) {c : Pos} (hc : w c = .dust)
    (hσ : stage c < σ) (e : Dir6) : drivesDust w a c e = drivesDust w b c e := by
  apply bool_eq_of_iff (drivesDust_iff hS hc e) (drivesDust_iff hS hc e)
  have key : ∀ f, f ≠ .dust → feeds w (c.step e) c f .dust = true →
      physDelivers w a (c.step e) f .dust = physDelivers w b (c.step e) f .dust := by
    intro f hf hfeed
    have hs : stage (c.step e) < σ := Nat.lt_of_le_of_lt (hF _ _ _ _ hfeed).1 hσ
    rcases source_cases f with rfl | rfl | hf'
    · exact absurd rfl hf
    · simp only [physDelivers, strong_agree hF hG (feeds_solid_src hfeed) hs]
    · rcases hf' with rfl | rfl | rfl <;>
        simp only [physDelivers, lit_agree hG hfeed (by simp) hs]
  constructor <;> rintro ⟨f, hf, hfeed, hl⟩ <;> refine ⟨f, hf, hfeed, ?_⟩
  · rw [← key f hf hfeed]; exact hl
  · rw [key f hf hfeed]; exact hl

/-- One step of the local maximum argument (the roles of `a` and `b` fixed). -/
theorem dust_step_below (hG : GatesBelow w stage σ a b) (ha : DustSettled w a)
    (hb : DustSettled w b) {p : Pos} (hp : w p = .dust) (hσ : stage p < σ)
    (hlt : b.level p < a.level p)
    (ih : ∀ n, w n = .dust → stage n < σ → a.level p < a.level n → a.level n = b.level n) :
    False := by
  have hpd : (w p).isDust = true := by simp [hp, Block.isDust]
  have hap := ha p hpd
  have hbp := hb p hpd
  unfold dustTarget at hap hbp
  have hdr : Dir6.all.any (drivesDust w a p) = Dir6.all.any (drivesDust w b p) :=
    any_congr' (fun e _ => drives_agree hS hF hG hp hσ e)
  rw [← hdr] at hbp
  by_cases hd : Dir6.all.any (drivesDust w a p) = true
  · simp only [hd, ite_true] at hap hbp
    omega
  · have hd' : Dir6.all.any (drivesDust w a p) = false := by simpa using hd
    simp only [hd', Bool.false_eq_true, ite_false] at hap hbp
    rcases foldl_max_witness (fun n => a.level n - 1) (dustNeighbors w p) 0 with h0 | ⟨n, hn, hfn⟩
    · omega
    · have hnd := isDust_iff.1 (mem_dustNeighbors_isDust hn)
      have hfeed := (dustNeighbors_iff hS hp n).1 hn
      have hnσ : stage n < σ := Nat.lt_of_le_of_lt (hF _ _ _ _ hfeed).1 hσ
      have hle := le_foldl_max (fun n => b.level n - 1) hn 0
      have := ih n hnd hnσ (by omega)
      omega

/-- In a finite world, dust below `σ` is determined by the gates below `σ`. -/
theorem dust_agree {cells : List Pos} (hfin : FiniteWorld w cells)
    (hG : GatesBelow w stage σ a b) (ha : DustSettled w a) (hb : DustSettled w b) :
    DustBelow w stage σ a b := by
  obtain ⟨B, hB⟩ := list_bound (fun p => max (a.level p) (b.level p)) cells
  have hcell : ∀ p, w p = .dust → p ∈ cells := by
    intro p hp
    by_cases hc : p ∈ cells
    · exact hc
    · rw [hfin p hc] at hp; exact absurd hp (by simp)
  have hG' : GatesBelow w stage σ b a := fun h hh hs => (hG h hh hs).symm
  have key : ∀ k, ∀ p, w p = .dust → stage p < σ →
      B < max (a.level p) (b.level p) + k → a.level p = b.level p := by
    intro k
    induction k with
    | zero =>
      intro p hp _ hlt
      have := hB p (hcell p hp)
      omega
    | succ k ih =>
      intro p hp hσ hlt
      rcases Nat.lt_trichotomy (a.level p) (b.level p) with hab | hab | hab
      · exfalso
        exact dust_step_below hS hF hG' hb ha hp hσ hab (fun n hn hnσ hlt' =>
          (ih n hn hnσ (by omega)).symm)
      · exact hab
      · exfalso
        exact dust_step_below hS hF hG ha hb hp hσ hab (fun n hn hnσ hlt' =>
          ih n hn hnσ (by omega))
  intro p hp hσ
  exact key (B + 1) p hp hσ (by omega)

/--
**Φ ⇒ `Staged`.** With `timing` (every feed stage-ordered, strictly into
repeaters) and the torch stage rule, a finite world with the placement rules is
`Staged` for the solver's own `Stage` values, for every lever input.
-/
theorem staged_of_timing {cells : List Pos} (hfin : FiniteWorld w cells)
    (hT : TorchStaged w stage) (input : Pos → Bool) : Staged w input stage := by
  intro g hg a b ha hb hG
  have hD := dust_agree hS hF hfin hG ha hb
  unfold gateTarget
  split
  next => rfl
  next t hgt =>
    have hsup := isSolid_iff.1 (hS.torch g t hgt)
    rw [block_agree hF hG hD hsup (hT g t hgt)]
  next d hgr =>
    apply bool_eq_of_iff (repeaterInput_iff hS hgr) (repeaterInput_iff hS hgr)
    have key : ∀ s f, feeds w s g f .repeater = true →
        physDelivers w a s f .repeater = physDelivers w b s f .repeater := by
      intro s f hfeed
      have hs : stage s < stage g := (hF _ _ _ _ hfeed).2 rfl
      rcases source_cases f with rfl | rfl | hf
      · simp only [physDelivers, hD s (feeds_dust_src hfeed) hs]
      · simp only [physDelivers, block_agree hF hG hD (feeds_solid_src hfeed) hs]
      · rcases hf with rfl | rfl | rfl <;>
          simp only [physDelivers, lit_agree hG hfeed (by simp) hs]
    constructor <;> rintro ⟨s, f, hfeed, hl⟩ <;> refine ⟨s, f, hfeed, ?_⟩
    · rw [← key s f hfeed]; exact hl
    · rw [key s f hfeed]; exact hl
  next h1 h2 h3 =>
    exfalso
    unfold isGate at hg
    split at hg <;> simp_all

end Agree

/-! ## G1 for combinational Exact solutions -/

section G1

variable {Case : Type} {m : Mode} {w : World} {pw : Case → Pos → Bool} {stage : Pos → Nat}

/--
**G1 (combinational, timing mode).** Let a finite world satisfy the placement
rules and let `pw` be the per-case power of a Φ solution in a mode with every
forward implication and the repeater reverse ones, with `Reach15`, and let
`stage` be its `Stage` values under `timing`. Then for every case `q`, with the
levers reading `Powered[q, ·]`:

1. the decoded state is settled (S-a);
2. every settled state agrees with it on every gate output and dust level (S-b);
3. every S1 run from a dust-settled state with sane pending counters agrees with
   it from tick `(S + 1) * (D + 1)` on, for stage bound `S` and delay bound `D` (S-c).
-/
theorem g1_combinational {cells : List Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    (hm : ModeOK m) (hΦ : PhiSA m w pw) (h15 : Reach15 w pw)
    (hF : FeedsStaged w stage) (hT : TorchStaged w stage) (q : Case) :
    Settled w (decodeState w (pw q)) (pw q) ∧
    (∀ st, Settled w st (pw q) →
      GateAgree w st (decodeState w (pw q)) ∧ DustAgree w st (decodeState w (pw q))) ∧
    (∀ (rep : Pos → Nat) (r : Nat → TState) (S D : Nat),
      (∀ g, isGate w g = true → stage g ≤ S) →
      (∀ g, isGate w g = true → gateDelay w rep g ≤ D) →
      IsRun w (pw q) rep r → DustSettled w (r 0).st → PendOK w rep (r 0).pend →
      ∀ t, (S + 1) * (D + 1) ≤ t →
        GateAgree w (r t).st (decodeState w (pw q)) ∧
        DustAgree w (r t).st (decodeState w (pw q))) := by
  have hsa := settled_of_phi hS hm hΦ h15 q
  have hst := staged_of_timing hS hF hfin hT (pw q)
  refine ⟨hsa, fun st h => settled_unique hfin hst h hsa, ?_⟩
  intro rep r S D hSb hD hrun hd0 hp0 t ht
  exact settled_unique hfin hst (converges_uniform hst hSb hD hrun hd0 hp0 t ht) hsa

end G1

end RedstoneFormal.Geo
