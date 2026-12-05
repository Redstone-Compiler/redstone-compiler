import RedstoneFormal.Domain.Locality
import RedstoneFormal.SettledA

/-!
# Domain theory: exact boundary summaries and the Boolean relaxation

Track T4 of `docs/frontier_dp_optimal.md` (frontier dynamic programming instead
of SAT). Two facts about the physical semantics S0 (`Physics.lean`), stated
without Φ, plus one bridge to Φ:

* **State read radius.** A cell's settledness reads the *state* (lit bits and
  dust levels) only within distance 2 (`cellSettled_slocal`); the world is
  read within distance 4 (`cellSettled_local`, `Locality.lean`).
* **Exact boundary summary.** Cut space into two sides `L` (a Boolean
  predicate on cells). The *strip* is every cell within distance 4 of the
  other side. If two half-solutions agree on the strip (blocks, lit bits,
  levels), the glued world and state are settled exactly when each half is
  settled on its own side (`settled_glue_iff`). So the strip contents are a
  lossless summary of a left part: two left parts with the same strip contents
  have the same set of compatible right parts (`summary_exact`). This is the
  `Next(L₁) = Next(L₂)` of `docs/exact_boundary_representation.md`, with the
  summary that experiment lacked: the one-slice summaries there failed, and
  `Locality.Interference` shows that separation 2 is not enough.
* **Boolean relaxation.** In a settled state with dust levels at most 15,
  driven dust is on, every on dust is *founded* (a chain of on dust along
  `dustNeighbors` ends at a driven dust: `founded_of_settled`), and torches and
  repeaters satisfy their Boolean equations (`settled_relaxed`). The frontier
  DP searches worlds that admit such Boolean states; every settled world does,
  so the DP minimum is a lower bound.
* **Bridge to Φ.** A Φ solution under the hypotheses of S-a decodes to such a
  state for every case (`phi_relaxed`). Hence `min R ≤ min Φ` for the same
  box, pins and blocks: the DP's minimum is a lower bound on the Exact
  placer's optimum, relative to the Lean transcription of Φ.

What is *not* proved here: that the Rust DP implements this relaxation (its
local encoding with guessed `pw`/`strong` claims and dust shapes, and the
window DP itself). That is tested against an independent global checker
(`fast_opt_dp.rs`).
-/

namespace RedstoneFormal.Domain

open RedstoneFormal.Physics

/-! ## The state read radius -/

/-- Two states agree (lit bits and levels) within distance `r` of `p`. -/
def StateNear (r : Nat) (p : Pos) (a b : State) : Prop :=
  ∀ q, dist1 p q ≤ r → a.lit q = b.lit q ∧ a.level q = b.level q

namespace StateNear

variable {r : Nat} {p : Pos} {a b : State}

theorem step (h : StateNear (r + 1) p a b) (e : Dir6) : StateNear r (p.step e) a b :=
  fun q hq => h q (by have := dist1_step p e q; omega)

theorem step4 (h : StateNear (r + 1) p a b) (d : Dir4) : StateNear r (p.step4 d) a b :=
  fun q hq => h q (by have := dist1_step4 p d q; omega)

theorem mono {s : Nat} (h : StateNear s p a b) (hrs : r ≤ s) : StateNear r p a b :=
  fun q hq => h q (by omega)

theorem lit (h : StateNear r p a b) : a.lit p = b.lit p := (h p (by simp [dist1_self])).1

theorem level (h : StateNear r p a b) : a.level p = b.level p := (h p (by simp [dist1_self])).2

end StateNear

section StateLocal

variable {w : World} {a b : State}

theorem strongPowered_slocal {c : Pos} (h : StateNear 1 c a b) :
    strongPowered w a c = strongPowered w b c := by
  have h2 := (h.step .down).lit
  have h3 : Dir4.all.any (fun d => w (c.step4 d) == .repeater d && a.lit (c.step4 d)) =
      Dir4.all.any (fun d => w (c.step4 d) == .repeater d && b.lit (c.step4 d)) :=
    any_congr' (fun d _ => by rw [(h.step4 d).lit])
  have h4 : Attach.all.any (fun x =>
        w (c.step x.dir.opposite) == .switch x && a.lit (c.step x.dir.opposite)) =
      Attach.all.any (fun x =>
        w (c.step x.dir.opposite) == .switch x && b.lit (c.step x.dir.opposite)) :=
    any_congr' (fun x _ => by rw [(h.step x.dir.opposite).lit])
  simp only [strongPowered, h2, h3, h4]

theorem dustPowered_slocal {c : Pos} (h : StateNear 1 c a b) :
    dustPowered w a c = dustPowered w b c := by
  have h2 := (h.step .up).level
  have h3 : Dir4.all.any (fun d => points w (c.step4 d) d.opposite &&
        decide (a.level (c.step4 d) > 0)) =
      Dir4.all.any (fun d => points w (c.step4 d) d.opposite &&
        decide (b.level (c.step4 d) > 0)) :=
    any_congr' (fun d _ => by rw [(h.step4 d).level])
  simp only [dustPowered, h2, h3]

theorem blockPowered_slocal {c : Pos} (h : StateNear 1 c a b) :
    blockPowered w a c = blockPowered w b c := by
  simp only [blockPowered, strongPowered_slocal h, dustPowered_slocal h]

theorem drivesDust_slocal {c : Pos} (h : StateNear 2 c a b) (e : Dir6) :
    drivesDust w a c e = drivesDust w b c e := by
  have hn := h.step e
  unfold drivesDust
  simp only
  split
  · rw [hn.lit]
  · rw [hn.lit]
  · rw [hn.lit]
  · exact strongPowered_slocal hn
  · rfl

theorem dist_of_mem_dustNeighbors {c q : Pos} (h : q ∈ dustNeighbors w c) : dist1 c q ≤ 2 := by
  unfold dustNeighbors at h
  rw [List.mem_filter] at h
  obtain ⟨h, _⟩ := h
  rw [List.mem_flatMap] at h
  obtain ⟨d, _, hq⟩ := h
  simp only [List.mem_cons] at hq
  rcases hq with rfl | hq
  · cases d <;> simp only [dist1, Pos.step4, Pos.step, Dir4.toDir6] <;> omega
  · split at hq
    · split at hq
      · simp at hq
      · simp only [List.mem_singleton] at hq
        subst hq
        cases d <;> simp only [dist1, Pos.step4, Pos.step, Dir4.toDir6] <;> omega
    · simp only [List.mem_singleton] at hq
      subst hq
      cases d <;> simp only [dist1, Pos.step4, Pos.step, Dir4.toDir6] <;> omega

theorem foldl_level_congr (l : List Pos) (hl : ∀ n ∈ l, a.level n = b.level n) (m : Nat) :
    l.foldl (fun m n => max m (a.level n - 1)) m =
      l.foldl (fun m n => max m (b.level n - 1)) m := by
  induction l generalizing m with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    rw [hl x (by simp)]
    exact ih (fun n hn => hl n (by simp [hn])) _

theorem dustTarget_slocal {c : Pos} (h : StateNear 2 c a b) :
    dustTarget w a c = dustTarget w b c := by
  have hd : Dir6.all.any (drivesDust w a c) = Dir6.all.any (drivesDust w b c) :=
    any_congr' (fun e _ => drivesDust_slocal h e)
  unfold dustTarget
  rw [hd]
  split
  · rfl
  · exact foldl_level_congr _ (fun n hn => (h n (dist_of_mem_dustNeighbors hn)).2) 0

theorem repeaterInput_slocal {r : Pos} (h : StateNear 2 r a b) (d : Dir4) :
    repeaterInput w a r d = repeaterInput w b r d := by
  have hn := h.step4 d
  unfold repeaterInput
  simp only
  split
  · rw [hn.level]
  · rw [hn.lit]
  · rw [hn.lit]
  · rw [hn.lit]
  · exact blockPowered_slocal hn
  · rfl

/-- **State read radius.** A cell's settledness reads the state within distance 2. -/
theorem cellSettled_slocal (input : Pos → Bool) {p : Pos} (h : StateNear 2 p a b) :
    cellSettled w a input p = cellSettled w b input p := by
  unfold cellSettled
  split
  · rw [h.lit]
  · next t _ => rw [h.lit, blockPowered_slocal (h.step t.dir)]
  · next d _ => rw [h.lit, repeaterInput_slocal h d]
  · rw [h.level, dustTarget_slocal h]
  · rfl

end StateLocal

/-! ## Gluing two halves along a cut -/

section Glue

/-- Cells within distance 4 of the other side of the cut `L`. -/
def Strip (L : Pos → Bool) (q : Pos) : Prop :=
  ∃ p, L p ≠ L q ∧ dist1 p q ≤ 4

/-- The world `w₁` on side `L`, `w₂` elsewhere. -/
def glueW (L : Pos → Bool) (w₁ w₂ : World) : World :=
  fun q => if L q then w₁ q else w₂ q

def glueS (L : Pos → Bool) (a b : State) : State :=
  ⟨fun q => if L q then a.lit q else b.lit q, fun q => if L q then a.level q else b.level q⟩

def glueI (L : Pos → Bool) (i j : Pos → Bool) : Pos → Bool :=
  fun q => if L q then i q else j q

/-- The boundary summary: blocks, lit bits and levels on the strip. -/
structure StripAgree (L : Pos → Bool) (w₁ w₂ : World) (a b : State) : Prop where
  world : ∀ q, Strip L q → w₁ q = w₂ q
  lit : ∀ q, Strip L q → a.lit q = b.lit q
  level : ∀ q, Strip L q → a.level q = b.level q

variable {L : Pos → Bool} {w₁ w₂ : World} {a b : State} {i j : Pos → Bool}

theorem StripAgree.symm (h : StripAgree L w₁ w₂ a b) :
    StripAgree (fun q => !L q) w₂ w₁ b a where
  world q hq := by
    obtain ⟨p, hp, hd⟩ := hq
    exact (h.world q ⟨p, fun e => hp (by simp only [e]), hd⟩).symm
  lit q hq := by
    obtain ⟨p, hp, hd⟩ := hq
    exact (h.lit q ⟨p, fun e => hp (by simp only [e]), hd⟩).symm
  level q hq := by
    obtain ⟨p, hp, hd⟩ := hq
    exact (h.level q ⟨p, fun e => hp (by simp only [e]), hd⟩).symm

theorem cellSettled_input {w : World} {st : State} {i j : Pos → Bool} {p : Pos}
    (h : i p = j p) : cellSettled w st i p = cellSettled w st j p :=
  cellSettled_congr_state (fun _ _ => rfl) (fun _ _ => rfl) h

/-- On side `L`, the glued solution is settled exactly where the left half is. -/
theorem cellSettled_glue_left (hA : StripAgree L w₁ w₂ a b) {p : Pos} (hp : L p = true) :
    cellSettled (glueW L w₁ w₂) (glueS L a b) (glueI L i j) p = cellSettled w₁ a i p := by
  have hw : AgreeNear 4 p (glueW L w₁ w₂) w₁ := by
    intro q hq
    cases hL : L q
    · have hst : Strip L q := ⟨p, by simp [hp, hL], hq⟩
      simp only [glueW, hL, Bool.false_eq_true, ite_false]
      exact (hA.world q hst).symm
    · simp [glueW, hL]
  have hs : StateNear 2 p (glueS L a b) a := by
    intro q hq
    cases hL : L q
    · have hst : Strip L q := ⟨p, by simp [hp, hL], by omega⟩
      simp only [glueS, hL, Bool.false_eq_true, ite_false]
      exact ⟨(hA.lit q hst).symm, (hA.level q hst).symm⟩
    · simp [glueS, hL]
  rw [cellSettled_local _ _ hw, cellSettled_slocal _ hs]
  exact cellSettled_input (by simp [glueI, hp])

theorem glue_not (L : Pos → Bool) (w₁ w₂ : World) :
    glueW (fun q => !L q) w₂ w₁ = glueW L w₁ w₂ := by
  funext q; unfold glueW; cases h : L q <;> simp [h]

theorem glueS_not (L : Pos → Bool) (a b : State) :
    glueS (fun q => !L q) b a = glueS L a b := by
  unfold glueS; congr 1 <;> funext q <;> cases h : L q <;> simp [h]

theorem glueI_not (L : Pos → Bool) (i j : Pos → Bool) :
    glueI (fun q => !L q) j i = glueI L i j := by
  funext q; unfold glueI; cases h : L q <;> simp [h]

theorem cellSettled_glue_right (hA : StripAgree L w₁ w₂ a b) {p : Pos} (hp : L p = false) :
    cellSettled (glueW L w₁ w₂) (glueS L a b) (glueI L i j) p = cellSettled w₂ b j p := by
  rw [← glue_not, ← glueS_not, ← glueI_not]
  exact cellSettled_glue_left hA.symm (by simp [hp])

/-- **Gluing.** Two halves that agree on the strip glue to a settled solution
exactly when each half is settled on its own side. -/
theorem settled_glue_iff (hA : StripAgree L w₁ w₂ a b) :
    Settled (glueW L w₁ w₂) (glueS L a b) (glueI L i j) ↔
      (∀ p, L p = true → cellSettled w₁ a i p = true) ∧
        (∀ p, L p = false → cellSettled w₂ b j p = true) := by
  constructor
  · intro h
    exact ⟨fun p hp => (cellSettled_glue_left hA hp) ▸ h p,
      fun p hp => (cellSettled_glue_right hA hp) ▸ h p⟩
  · rintro ⟨hl, hr⟩ p
    cases hp : L p
    · rw [cellSettled_glue_right hA hp]; exact hr p hp
    · rw [cellSettled_glue_left hA hp]; exact hl p hp

/-- **Exact boundary summary.** Two left halves, each settled on its side, that
show the same strip to a right half have the same compatible right halves. -/
theorem summary_exact {w₁' : World} {a' : State} {i' : Pos → Bool}
    (h₁ : StripAgree L w₁ w₂ a b) (h₁' : StripAgree L w₁' w₂ a' b)
    (hs₁ : ∀ p, L p = true → cellSettled w₁ a i p = true)
    (hs₁' : ∀ p, L p = true → cellSettled w₁' a' i' p = true) :
    Settled (glueW L w₁ w₂) (glueS L a b) (glueI L i j) ↔
      Settled (glueW L w₁' w₂) (glueS L a' b) (glueI L i' j) := by
  rw [settled_glue_iff h₁, settled_glue_iff h₁']
  exact ⟨fun h => ⟨hs₁', h.2⟩, fun h => ⟨hs₁, h.2⟩⟩

end Glue

/-! ## The Boolean relaxation -/

section Relaxation

variable {w : World} {st : State} {input : Pos → Bool}

/-- Founded dust power: driven, or on with a founded dust neighbour. -/
inductive Founded (w : World) (st : State) : Pos → Prop
  | driven {c : Pos} : (w c).isDust = true → Dir6.all.any (drivesDust w st c) = true →
      Founded w st c
  | step {c n : Pos} : (w c).isDust = true → st.level c > 0 → n ∈ dustNeighbors w c →
      Founded w st n → Founded w st c

theorem foldl_max_cases {α : Type} (f : α → Nat) :
    ∀ (l : List α) (m : Nat), l.foldl (fun acc x => max acc (f x)) m = m ∨
      ∃ x ∈ l, l.foldl (fun acc x => max acc (f x)) m = f x
  | [], _ => Or.inl rfl
  | x :: xs, m => by
    simp only [List.foldl_cons]
    rcases foldl_max_cases f xs (max m (f x)) with h | ⟨y, hy, h⟩
    · rw [h]
      rcases Nat.le_total m (f x) with hm | hm
      · exact Or.inr ⟨x, by simp, Nat.max_eq_right hm⟩
      · exact Or.inl (Nat.max_eq_left hm)
    · exact Or.inr ⟨y, by simp [hy], h⟩

theorem dust_level_eq (hs : Settled w st input) {c : Pos} (hd : (w c).isDust = true) :
    st.level c = dustTarget w st c := by
  have h := hs c
  have hw : w c = .dust := by cases hc : w c <;> simp_all [Block.isDust]
  simp only [cellSettled, hw, beq_iff_eq] at h
  exact h

theorem mem_dustNeighbors_dust {c n : Pos} (h : n ∈ dustNeighbors w c) : (w n).isDust = true := by
  unfold dustNeighbors at h
  exact (List.mem_filter.1 h).2

/-- **Founded power.** With levels at most 15, every on dust of a settled state
reaches a driven dust along `dustNeighbors` through on dust. -/
theorem founded_of_settled (hs : Settled w st input)
    (hb : ∀ c, (w c).isDust = true → st.level c ≤ 15) :
    ∀ c, (w c).isDust = true → st.level c > 0 → Founded w st c := by
  suffices H : ∀ m c, 15 - st.level c ≤ m → (w c).isDust = true → st.level c > 0 →
      Founded w st c from fun c => H _ c (Nat.le_refl _)
  intro m
  induction m with
  | zero =>
    intro c hm hd hpos
    have hl := dust_level_eq hs hd
    unfold dustTarget at hl
    split at hl
    · exact .driven hd (by assumption)
    · rcases foldl_max_cases (fun n => st.level n - 1) (dustNeighbors w c) 0 with h | ⟨n, hn, h⟩
      · omega
      · have := hb n (mem_dustNeighbors_dust hn)
        have := hb c hd
        omega
  | succ m ih =>
    intro c hm hd hpos
    have hl := dust_level_eq hs hd
    unfold dustTarget at hl
    split at hl
    · exact .driven hd (by assumption)
    · rcases foldl_max_cases (fun n => st.level n - 1) (dustNeighbors w c) 0 with h | ⟨n, hn, h⟩
      · omega
      · have hnd := mem_dustNeighbors_dust hn
        have := hb n hnd
        exact .step hd hpos hn (ih n (by omega) hnd (by omega))

/-- The Boolean conditions the frontier DP checks, read off a settled state
with `on = level > 0`. -/
structure Relaxed (w : World) (st : State) : Prop where
  driven_on : ∀ c, (w c).isDust = true → Dir6.all.any (drivesDust w st c) = true →
    st.level c > 0
  founded : ∀ c, (w c).isDust = true → st.level c > 0 → Founded w st c
  torch : ∀ t a, w t = .torch a → st.lit t = !blockPowered w st (t.step a.dir)
  repeater : ∀ r d, w r = .repeater d → st.lit r = repeaterInput w st r d

/-- **Soundness of the relaxation.** -/
theorem settled_relaxed (hs : Settled w st input)
    (hb : ∀ c, (w c).isDust = true → st.level c ≤ 15) : Relaxed w st where
  driven_on c hd hdr := by
    have hl := dust_level_eq hs hd
    unfold dustTarget at hl
    simp only [hdr, ite_true] at hl
    omega
  founded := founded_of_settled hs hb
  torch t a ht := by
    have h := hs t
    simp only [cellSettled, ht, beq_iff_eq] at h
    exact h
  repeater r d hr := by
    have h := hs r
    simp only [cellSettled, hr, beq_iff_eq] at h
    exact h

end Relaxation

/-! ## Every Φ solution is in the relaxation -/

/-- **Φ ⊆ R.** Under the hypotheses of S-a, the decoded state of every case
satisfies the Boolean relaxation; with `settled_of_phi` the levers read the
case's input bits. So any world Φ accepts is a world the DP accepts, and the
DP's minimum is a lower bound on Φ's. -/
theorem phi_relaxed {Case : Type} {m : RedstoneFormal.Mode} {w : World} {pw : Case → Pos → Bool}
    (hS : Geo.Support w) (hm : Geo.ModeOK m) (hΦ : Geo.PhiSA m w pw) (h15 : Geo.Reach15 w pw)
    (q : Case) :
    Settled w (Geo.decodeState w (pw q)) (pw q) ∧ Relaxed w (Geo.decodeState w (pw q)) := by
  have hs := Geo.settled_of_phi hS hm hΦ h15 q
  refine ⟨hs, settled_relaxed hs ?_⟩
  intro c _
  simp only [Geo.decodeState, Geo.level]
  split <;> omega

end RedstoneFormal.Domain
