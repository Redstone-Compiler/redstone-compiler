import RedstoneFormal.Spec
import RedstoneFormal.Domain.GeoMergedNet

/-!
# The class network against `Spec` (`docs/spec_relations.md` 2절)

The merged-mode projection `MergedNet.phys_projects_to_merged_network` holds for every
finite, supported, `GateAcyclic` S0 layout with **`DustUniform`** (dust feeding dust has the
same on/off value in every case); it needs no `WireRanked` and no `Reach15`. A `Spec` member
has everything but `DustUniform`, and `DustUniform` is a genuine physical restriction: a
dust wire longer than 15 cells ends at level 0 next to a cell at level 1.

**`dustUniform_of_small`** (proved): in a settled state of a supported finite world, a dust
at level 1 heads a chain of 15 distinct dust cells at levels `1 .. 15` (`dust_chain`), each on
its own solid block, so the world has at least 30 non-air blocks. Below 30 blocks every
settled state is `DustUniform`.

**`spec_merged_interference_bound`** (proved): for every `Spec` member (any pin rule), if
every merged class network (`ClassNetM` with `ContribStrong`, ranks in `1..cost`, a support
and a torch plan) of the instance with **full vocabulary** (`vocab = fun _ => True`) has
`levers + cost + overload + clash ≥ L`, and `L ≤ 30`, the member has at least `L` blocks.
The instance shape is the projected one: `2 ^ n` cases, merged, the outputs `outMasks I`,
the inputs `n` distinct single-bit masks.

What it does **not** give: the netlist-vocabulary values of `geo_bound` (Rust
`encode::vocabulary`, `of_class_problem`). Those are Φ bounds (Φ's class variables range
over the netlist vocabulary); a `Spec` member may use any class. The default-mode
`ClassNet` bound needs `WireRanked` with exact drivers, which the 8-block NAND violates
(it is a `Spec` member with 8 < 9 blocks, `SpecWitness.nand8_spec`), so it is no `Spec`
bound at all.

No `sorry`, no `native_decide`.
-/

namespace RedstoneFormal.Spec

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Lib
open RedstoneFormal.Domain.Net RedstoneFormal.Domain.Proj RedstoneFormal.Domain.Supp
  RedstoneFormal.Domain.Interf RedstoneFormal.Domain.MergedNet

/-! ## Short dust wires are uniform -/

section Uniform

variable {w : World} {cells : List Pos}

/-- **A lit dust heads a chain to level 15.** A dust at level `15 - j > 0` in a settled
state heads `j + 1` distinct dust cells, all at least as high. -/
theorem dust_chain {st : State} {i : Pos → Bool} (hs : Settled w st i) :
    ∀ j c, w c = .dust → 0 < st.level c → st.level c + j = 15 →
      ∃ l : List Pos, l.length = j + 1 ∧ l.Nodup ∧ ∀ d ∈ l, w d = .dust ∧ st.level c ≤ st.level d := by
  intro j
  induction j with
  | zero =>
    intro c hc _ _
    exact ⟨[c], rfl, by simp, fun d hd => by
      rw [List.mem_singleton.1 hd]; exact ⟨hc, Nat.le_refl _⟩⟩
  | succ j ih =>
    intro c hc hpos hlv
    have h := hs c
    simp only [cellSettled, hc, beq_iff_eq] at h
    by_cases hd : Dir6.all.any (drivesDust w st c) = true
    · simp only [dustTarget, hd, ↓reduceIte] at h
      omega
    · have ht : dustTarget w st c =
          (dustNeighbors w c).foldl (fun m n => max m (st.level n - 1)) 0 := by
        unfold dustTarget
        simp only [hd, Bool.false_eq_true, ↓reduceIte]
      rw [ht] at h
      rcases foldl_max_witness (fun n => st.level n - 1) (dustNeighbors w c) 0 with h0 | ⟨m, hm, hfm⟩
      · omega
      · have hmd := isDust_iff.1 (mem_dustNeighbors_isDust hm)
        have hlm : st.level m = st.level c + 1 := by omega
        obtain ⟨l, hl, hnd, hall⟩ := ih m hmd (by omega) (by omega)
        refine ⟨c :: l, by simp [hl], List.nodup_cons.2 ⟨fun hcl => ?_, hnd⟩, fun d hd => ?_⟩
        · have := (hall c hcl).2; omega
        · rcases List.mem_cons.1 hd with rfl | hd
          · exact ⟨hc, Nat.le_refl _⟩
          · exact ⟨(hall d hd).1, by have := (hall d hd).2; omega⟩

theorem step_down_inj {p q : Pos} (h : p.step .down = q.step .down) : p = q := by
  rw [← Domain.step_down_up p, ← Domain.step_down_up q, h]

/-- **A dust at level 1 costs 30 blocks**: its chain of 15 dust cells and their 15 blocks. -/
theorem thirty_of_level_one (hfin : FiniteWorld w cells) (hS : Support w) {st : State}
    {i : Pos → Bool} (hs : Settled w st i) {c : Pos} (hc : w c = .dust) (h1 : st.level c = 1) :
    30 ≤ blocks w cells := by
  obtain ⟨l, hl, hnd, hall⟩ := dust_chain hs 14 c hc (by omega) (by omega)
  have hsol : ∀ d ∈ l, w (d.step .down) = .solid := fun d hd => isSolid_eq (hS.dust d (hall d hd).1)
  have hnd2 : (l ++ l.map (·.step .down)).Nodup := by
    refine List.nodup_append.2 ⟨hnd, List.pairwise_map.2 (hnd.imp fun hne he => hne (step_down_inj he)), ?_⟩
    intro a ha b hb hab
    obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hb
    have h1 := (hall a ha).1
    rw [hab, hsol d hd] at h1
    cases h1
  have := length_le_blocks hfin hnd2 (by
    intro p hp
    rcases List.mem_append.1 hp with hp | hp
    · rw [(hall p hp).1]; exact fun h => by cases h
    · obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hp
      rw [hsol d hd]; exact fun h => by cases h)
  simp only [List.length_append, List.length_map, hl] at this
  omega

/-- Below 30 blocks a lit dust lights every dust it feeds. -/
theorem lit_of_feeds (hfin : FiniteWorld w cells) (hS : Support w) {st : State} {i : Pos → Bool}
    (hs : Settled w st i) (hb : blocks w cells < 30) {a b : Pos}
    (hf : feeds w a b .dust .dust = true) (ha : 0 < st.level a) : 0 < st.level b := by
  have hbd := feeds_dust_dst hf
  refine Nat.pos_of_ne_zero fun h0 => ?_
  have h := hs b
  simp only [cellSettled, hbd, beq_iff_eq] at h
  by_cases hd : Dir6.all.any (drivesDust w st b) = true
  · simp only [dustTarget, hd, ↓reduceIte] at h
    omega
  · have ht : dustTarget w st b =
        (dustNeighbors w b).foldl (fun m n => max m (st.level n - 1)) 0 := by
      unfold dustTarget
      simp only [hd, Bool.false_eq_true, ↓reduceIte]
    rw [ht] at h
    have hmem := (dustNeighbors_iff hS hbd a).2 hf
    have hle := le_foldl_max (fun n => st.level n - 1) hmem 0
    have h1 : st.level a = 1 := by omega
    have := thirty_of_level_one hfin hS hs (feeds_dust_src hf) h1
    omega

/-- **`DustUniform` below 30 blocks** (any settled states, any mode). -/
theorem dustUniform_of_small (hfin : FiniteWorld w cells) (hS : Support w) {sel : Nat → State}
    {enc : Nat → Pos → Bool} {N : Nat} (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hb : blocks w cells < 30) : DustUniform w sel N := by
  intro a b k hf hk
  have had := feeds_dust_src hf
  have hbd := feeds_dust_dst hf
  have h1 := lit_of_feeds hfin hS (hsel k hk) hb hf
  have h2 := lit_of_feeds hfin hS (hsel k hk) hb (feeds_dust_symm hf)
  simp only [onSt, had, hbd]
  by_cases ha : 0 < (sel k).level a
  · simp [ha, h1 ha]
  · have hb' : ¬ 0 < (sel k).level b := fun hb' => ha (h2 hb')
    simp [ha, hb']

end Uniform

/-! ## The merged class-network bound for `Spec` -/

/-- The truth table of input bit `k` over `2 ^ n` cases. -/
def inMask (n k : Nat) : Nat := toMask (fun x => x.testBit k) (2 ^ n)

/-- The problems a `Spec` member of `I` projects to: `2 ^ n` cases, merged, full
vocabulary, outputs `outMasks I`, inputs `n` distinct single-bit masks. -/
def SpecProblem (I : Instance) (Pr : Problem) : Prop :=
  Pr.N = 2 ^ I.n ∧ Pr.merged = true ∧ Pr.vocab = (fun _ => True) ∧ Pr.outputs = outMasks I ∧
    Pr.inputs.length = I.n ∧ Pr.inputs.Nodup ∧ ∀ i ∈ Pr.inputs, ∃ k, k < I.n ∧ i = inMask I.n k

theorem testBit_inMask {n k x : Nat} (hx : x < 2 ^ n) : (inMask n k).testBit x = x.testBit k := by
  simp [inMask, testBit_toMask, hx]

theorem inMask_inj {n k k' : Nat} (hk : k < n) (h : inMask n k = inMask n k') : k = k' := by
  have hx : 2 ^ k < 2 ^ n := Nat.pow_lt_pow_right (by decide) hk
  have := congrArg (fun m => m.testBit (2 ^ k)) h
  simp only [testBit_inMask hx, testBit_two_pow_eq] at this
  simpa using this.symm

/--
**The merged interference bound is a `Spec` lower bound** (any pin rule). If every merged
class network of a projected problem (`SpecProblem`: full vocabulary) with `ContribStrong`,
ranks in `1..cost`, a support plan and a torch plan has `levers + cost + overload + clash ≥ L`,
every `Spec` member has at least `min L 30` blocks. Hypotheses beyond `Spec`: none but
non-constant-0 outputs.
-/
theorem spec_merged_interference_bound {P : PinRule} {I : Instance} {w : World}
    (h : Spec P I w) (hnz : ∀ m ∈ outMasks I, m ≠ 0) {L : Nat} (hL30 : L ≤ 30)
    (hL : ∀ Pr net sup ts, SpecProblem I Pr → ClassNetM Pr net → ContribStrong Pr net →
      (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) → SupportPlan Pr.N net sup →
      TorchPlan Pr.N net ts → L ≤ Pr.inputs.length + cost net + overload sup + clash net sup ts) :
    L ≤ blocks w I.box.cells := by
  by_cases hb30 : 30 ≤ blocks w I.box.cells
  · omega
  have hb : blocks w I.box.cells < 30 := by omega
  have hfin := h.finite
  obtain ⟨-, hS, ⟨stage, hga⟩, -, ls, enc, outs, hll, hln, hlen, hbits, hinj, hex, hmap, hout⟩ := h
  let N := 2 ^ I.n
  let sel : Nat → State := fun x => Classical.choose (hex x)
  have hsel : ∀ k, k < N → Settled w (sel k) (enc k) := fun k _ => Classical.choose_spec (hex k)
  have hU := dustUniform_of_small hfin hS hsel hb
  let outsM : List (Pos × Nat) := outs.map fun o => (o.1, toMask o.2 N)
  have hmapM : outsM.map (·.2) = outMasks I := by
    simp only [outsM, outMasks, List.map_map, ← hmap]
    rfl
  have houtM : ∀ o ∈ outsM, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2 := by
    intro o ho
    obtain ⟨⟨p, φ⟩, hpo, rfl⟩ := List.mem_map.1 ho
    obtain ⟨hcell, -, himp⟩ := hout _ hpo
    refine ⟨hcell, hnz _ (by rw [← hmapM]; exact List.mem_map.2 ⟨_, ho, rfl⟩), ?_⟩
    apply toMask_congr
    intro k hk
    rw [← obsAt_eq_onSt hcell]
    exact (himp k).2 _ (hsel k hk)
  -- lever classes are single-bit masks
  have hcls : ∀ p ∈ ls, ∃ k, k < I.n ∧ cls w sel N p = inMask I.n k := by
    intro p hp
    obtain ⟨k, hk, hx⟩ := hbits p hp
    obtain ⟨a, ha⟩ := hll.switch p hp
    refine ⟨k, hk, toMask_congr fun x hx' => ?_⟩
    have hs := hsel x hx' p
    simp only [cellSettled, ha, beq_iff_eq] at hs
    simp only [onSt, ha, hs, hx]
  have hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q :=
    fun p hp q hq he => hinj p hp q hq he
  have hpr : SpecProblem I (probOf w sel N ls (outsM.map (·.2)) true (fun _ => True)) := by
    refine ⟨rfl, rfl, rfl, hmapM, by simp [probOf, hlen], ?_, ?_⟩
    · simp only [probOf]
      refine List.pairwise_map.2 (hln.imp_of_mem fun {p q} hp hq hne he => hne ?_)
      apply hinj p hp q hq
      intro x hx
      have e1 : (cls w sel N p).testBit x = enc x p := by
        have := hsel x hx p
        obtain ⟨a, ha⟩ := hll.switch p hp
        simp only [cellSettled, ha, beq_iff_eq] at this
        simp [cls, testBit_toMask, show x < N from hx, onSt, ha, this]
      have e2 : (cls w sel N q).testBit x = enc x q := by
        have := hsel x hx q
        obtain ⟨a, ha⟩ := hll.switch q hq
        simp only [cellSettled, ha, beq_iff_eq] at this
        simp [cls, testBit_toMask, show x < N from hx, onSt, ha, this]
      rw [← e1, ← e2, he]
    · intro i hi
      simp only [probOf, List.mem_map] at hi
      obtain ⟨p, hp, rfl⟩ := hi
      exact hcls p hp
  exact merged_interference_bound_sound hfin hS hga hsel hll hln hlin houtM (fun _ _ => trivial) hU
    (fun net sup ts h1 h2 h3 h4 h5 => by
      have := hL _ net sup ts hpr h1 h2 h3 h4 h5
      simpa [probOf] using this)

end RedstoneFormal.Spec
