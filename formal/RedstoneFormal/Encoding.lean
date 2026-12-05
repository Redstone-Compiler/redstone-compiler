import RedstoneFormal.Modes

/-!
# Encoding lemmas: the rsdsl encodings mean the per-case statements

`Phi.lean` states rule "건전성" and the torch rule over the per-case view
`powered q c`. The rsdsl model writes several of those implications through
other variables (`exact_placer.rsdsl`):

```text
def Powered[k, c]  := if raw_truth_bits { RawValue[k, c] } else { any(Sig[c] is Carry(j) for j where on(j, k)) }
def RawClass[c, j] := raw_truth_bits and not Kind[c] is Air and all(Powered[k,c] <-> on(j,k) for k: Case)
def Carries[c, j]  := if raw_truth_bits { RawClass[c,j] } else { Sig[c] is Carry(j) }
def Label[c, b]    := any(Carries[c,j] for j: Class where label_bit(j,b))
def LabelsMatch[s,t]  := all(Label[s,b] <-> Label[t,b] for b: LabelBit)
def SignalSubset[s,t] := all(CheckCase[k] and Powered[k,s] -> Powered[k,t] for k: Case where not omitted_electrical(k))
```

This file proves, with every assumption an explicit hypothesis:

* (a) `Encoded.labelsMatch_iff`: if `Sig` is one-hot and the label codes are
  faithful (`CodeFaithful`, `CodeZero`), `LabelsMatch[s,t] ⇔ ∀k. Powered[k,s] ⇔ Powered[k,t]`.
  `Encoded.labelComplement_iff` is the torch version with complement codes.
* (b) `Encoded.signalSubset_iff`: `SignalSubset` is exactly the per-case forward clause.
* (c) `labelled_of_rawClass`, `labelledOn_of_rawClass`: with raw truth bits,
  a cell that carries class `j` (`RawClass[c,j]`) has `Powered[·,c] = on(j,·)`,
  which is the `Labelled` equation the class lemmas use. `raw_not_labelled`
  shows that a total `Labelled` does not follow: an intermediate signal may
  carry no named class.

It then puts the branches together: `soundnessOn_of_rule` shows that the
rule's grounding under any flags implies `SoundnessOn checked fl.mode`, and
`rule_of_soundnessOn` the converse (labels constrain all rows, so that
direction needs every row checked). Likewise `torchRuleOn_of_clauses` and
`torchRule_iff_grouped` for the torch rule and the native
`refine_torch_functions` clauses.

The label code hypotheses are about `signal_labels` in `exact/dsl.rs`; they
are not proved here. `dsl.rs` tests them exhaustively for every vocabulary
over two inputs (`compact_codes_preserve_equality_and_complements`).
-/

namespace RedstoneFormal

variable {Cell Case Class Bit : Type}

/-- One candidate solution, projected onto what the soundness and torch rules read. -/
structure Encoded (Cell Case Class : Type) extends Electrical Cell Case where
  /-- `Carries[c, j]`: `Sig[c] is Carry(j)`, or `RawClass[c, j]` with raw truth bits. -/
  carries : Cell → Class → Prop
  /-- `CheckCase[k] and not omitted_electrical(k)`: the rows per-case clauses cover. -/
  checked : Case → Prop

/-! ## Label code hypotheses (`signal_labels`) -/

/-- Two classes get the same code exactly when they have the same truth function. -/
def CodeFaithful (on : Class → Case → Prop) (bit : Class → Bit → Prop) : Prop :=
  ∀ j j', (∀ b, bit j b ↔ bit j' b) ↔ (∀ k, on j k ↔ on j' k)

/-- The zero code (the label of `Empty`) belongs exactly to the all-off function. -/
def CodeZero (on : Class → Case → Prop) (bit : Class → Bit → Prop) : Prop :=
  ∀ j, (∀ b, ¬ bit j b) ↔ (∀ k, ¬ on j k)

/-- Complement functions get bitwise complement codes. -/
def CodeComplement (on : Class → Case → Prop) (bit : Class → Bit → Prop) : Prop :=
  ∀ j j', (∀ b, bit j b ↔ ¬ bit j' b) ↔ (∀ k, on j k ↔ ¬ on j' k)

/-- The all-ones code (the complement of `Empty`'s zero) belongs exactly to the all-on function. -/
def CodeFull (on : Class → Case → Prop) (bit : Class → Bit → Prop) : Prop :=
  ∀ j, (∀ b, bit j b) ↔ (∀ k, on j k)

namespace Encoded

variable (X : Encoded Cell Case Class)

/-- `Label[c, b] := any(Carries[c,j] for j: Class where label_bit(j,b))`. -/
def label (bit : Class → Bit → Prop) (c : Cell) (b : Bit) : Prop :=
  ∃ j, X.carries c j ∧ bit j b

/-- `LabelsMatch[s,t] := all(Label[s,b] <-> Label[t,b] for b: LabelBit)`. -/
def LabelsMatch (bit : Class → Bit → Prop) (s t : Cell) : Prop :=
  ∀ b, X.label bit s b ↔ X.label bit t b

/-- `SignalSubset[s,t]`: on every checked row, `s` on implies `t` on. -/
def SignalSubset (s t : Cell) : Prop :=
  ∀ k, X.checked k → X.powered k s → X.powered k t

/-- `Sig` is a `choice`: a cell carries at most one class (`Empty` carries none). -/
def OneHot : Prop :=
  ∀ c j j', X.carries c j → X.carries c j' → j = j'

/-- Class mode: `Powered[k,c] := any(Sig[c] is Carry(j) for j where on(j,k))`. The model's
extra `not known_air(c)` is implied, since a hard-fixed air cell can only choose `Empty`. -/
def ClassPowered (on : Class → Case → Prop) : Prop :=
  ∀ k c, X.powered k c ↔ ∃ j, X.carries c j ∧ on j k

variable {X}

theorem label_of_carries {bit : Class → Bit → Prop} (h1 : X.OneHot) {c : Cell} {j : Class}
    (hc : X.carries c j) (b : Bit) : X.label bit c b ↔ bit j b :=
  ⟨fun ⟨j', hj', hb⟩ => h1 c j j' hc hj' ▸ hb, fun hb => ⟨j, hc, hb⟩⟩

theorem label_of_empty {bit : Class → Bit → Prop} {c : Cell} (hc : ¬ ∃ j, X.carries c j)
    (b : Bit) : ¬ X.label bit c b :=
  fun ⟨j, hj, _⟩ => hc ⟨j, hj⟩

theorem powered_of_carries {on : Class → Case → Prop} (hp : X.ClassPowered on) (h1 : X.OneHot)
    {c : Cell} {j : Class} (hc : X.carries c j) (k : Case) : X.powered k c ↔ on j k := by
  rw [hp k c]
  exact ⟨fun ⟨j', hj', hk⟩ => h1 c j j' hc hj' ▸ hk, fun hk => ⟨j, hc, hk⟩⟩

theorem powered_of_empty {on : Class → Case → Prop} (hp : X.ClassPowered on) {c : Cell}
    (hc : ¬ ∃ j, X.carries c j) (k : Case) : ¬ X.powered k c := by
  rw [hp k c]
  exact fun ⟨j, hj, _⟩ => hc ⟨j, hj⟩

/-! ## (a) Label equality is per-case equality -/

/--
(a) With a one-hot `Sig` and faithful codes, the label test the model shares
between feeds is exactly "same power in every case".
-/
theorem labelsMatch_iff {on : Class → Case → Prop} {bit : Class → Bit → Prop}
    (hp : X.ClassPowered on) (h1 : X.OneHot) (hf : CodeFaithful on bit) (hz : CodeZero on bit)
    (s t : Cell) : X.LabelsMatch bit s t ↔ ∀ k, X.powered k s ↔ X.powered k t := by
  unfold LabelsMatch
  by_cases hs : ∃ j, X.carries s j <;> by_cases ht : ∃ j, X.carries t j
  · obtain ⟨j, hj⟩ := hs
    obtain ⟨j', hj'⟩ := ht
    simp only [label_of_carries h1 hj, label_of_carries h1 hj', powered_of_carries hp h1 hj,
      powered_of_carries hp h1 hj']
    exact hf j j'
  · obtain ⟨j, hj⟩ := hs
    constructor
    · intro h k
      have hoff := (hz j).1 fun b hb => label_of_empty ht b ((h b).1 ((label_of_carries h1 hj b).2 hb))
      exact ⟨fun hk => absurd ((powered_of_carries hp h1 hj k).1 hk) (hoff k),
        fun hk => absurd hk (powered_of_empty hp ht k)⟩
    · intro h b
      have hoff : ∀ k, ¬ on j k := fun k hk =>
        powered_of_empty hp ht k ((h k).1 ((powered_of_carries hp h1 hj k).2 hk))
      exact ⟨fun hb => absurd ((label_of_carries h1 hj b).1 hb) ((hz j).2 hoff b),
        fun hb => absurd hb (label_of_empty ht b)⟩
  · obtain ⟨j, hj⟩ := ht
    constructor
    · intro h k
      have hoff := (hz j).1 fun b hb => label_of_empty hs b ((h b).2 ((label_of_carries h1 hj b).2 hb))
      exact ⟨fun hk => absurd hk (powered_of_empty hp hs k),
        fun hk => absurd ((powered_of_carries hp h1 hj k).1 hk) (hoff k)⟩
    · intro h b
      have hoff : ∀ k, ¬ on j k := fun k hk =>
        powered_of_empty hp hs k ((h k).2 ((powered_of_carries hp h1 hj k).2 hk))
      exact ⟨fun hb => absurd hb (label_of_empty hs b),
        fun hb => absurd ((label_of_carries h1 hj b).1 hb) ((hz j).2 hoff b)⟩
  · exact ⟨fun _ k => ⟨fun h => absurd h (powered_of_empty hp hs k),
        fun h => absurd h (powered_of_empty hp ht k)⟩,
      fun _ b => ⟨fun h => absurd h (label_of_empty hs b), fun h => absurd h (label_of_empty ht b)⟩⟩

/-- `share_pair_tests` only shares the test: the per-bit clauses say the same thing. -/
theorem perBit_iff_labelsMatch {bit : Class → Bit → Prop} (P : Prop) (s t : Cell) :
    (∀ b, P → (X.label bit s b ↔ X.label bit t b)) ↔ (P → X.LabelsMatch bit s t) :=
  ⟨fun h hp b => h b hp, fun h b hp => h hp b⟩

/--
The torch rule with compact labels: `Label[c,b] <-> not Label[support,b]` for
every bit is "opposite power in every case", given complement codes. The
nonemptiness assumptions hold in the model (`LabelBit` has at least one bit,
`Case` at least one row).
-/
theorem labelComplement_iff {on : Class → Case → Prop} {bit : Class → Bit → Prop}
    (hp : X.ClassPowered on) (h1 : X.OneHot) (hc : CodeComplement on bit) (hfull : CodeFull on bit)
    (hb : Nonempty Bit) (hk : Nonempty Case) (c d : Cell) :
    (∀ b, X.label bit c b ↔ ¬ X.label bit d b) ↔ ∀ k, X.powered k c ↔ ¬ X.powered k d := by
  by_cases hcx : ∃ j, X.carries c j <;> by_cases hdx : ∃ j, X.carries d j
  · obtain ⟨j, hj⟩ := hcx
    obtain ⟨j', hj'⟩ := hdx
    simp only [label_of_carries h1 hj, label_of_carries h1 hj', powered_of_carries hp h1 hj,
      powered_of_carries hp h1 hj']
    exact hc j j'
  · obtain ⟨j, hj⟩ := hcx
    have hl : (∀ b, X.label bit c b ↔ ¬ X.label bit d b) ↔ ∀ b, bit j b :=
      ⟨fun h b => (label_of_carries h1 hj b).1 ((h b).2 (label_of_empty hdx b)),
        fun h b => ⟨fun _ => label_of_empty hdx b, fun _ => (label_of_carries h1 hj b).2 (h b)⟩⟩
    have hr : (∀ k, X.powered k c ↔ ¬ X.powered k d) ↔ ∀ k, on j k :=
      ⟨fun h k => (powered_of_carries hp h1 hj k).1 ((h k).2 (powered_of_empty hp hdx k)),
        fun h k => ⟨fun _ => powered_of_empty hp hdx k,
          fun _ => (powered_of_carries hp h1 hj k).2 (h k)⟩⟩
    rw [hl, hr]
    exact hfull j
  · obtain ⟨j, hj⟩ := hdx
    have hl : (∀ b, X.label bit c b ↔ ¬ X.label bit d b) ↔ ∀ b, bit j b := by
      constructor
      · intro h b
        apply Classical.byContradiction
        intro hn
        exact label_of_empty hcx b ((h b).2 fun hd => hn ((label_of_carries h1 hj b).1 hd))
      · intro h b
        exact ⟨fun hl => absurd hl (label_of_empty hcx b),
          fun hn => absurd ((label_of_carries h1 hj b).2 (h b)) hn⟩
    have hr : (∀ k, X.powered k c ↔ ¬ X.powered k d) ↔ ∀ k, on j k := by
      constructor
      · intro h k
        apply Classical.byContradiction
        intro hn
        exact powered_of_empty hp hcx k ((h k).2 fun hd => hn ((powered_of_carries hp h1 hj k).1 hd))
      · intro h k
        exact ⟨fun hl => absurd hl (powered_of_empty hp hcx k),
          fun hn => absurd ((powered_of_carries hp h1 hj k).2 (h k)) hn⟩
    rw [hl, hr]
    exact hfull j
  · obtain ⟨b⟩ := hb
    obtain ⟨k⟩ := hk
    exact ⟨fun h => absurd ((h b).2 (label_of_empty hdx b)) (label_of_empty hcx b),
      fun h => absurd ((h k).2 (powered_of_empty hp hdx k)) (powered_of_empty hp hcx k)⟩

/-! ## (b) The shared subset test is the per-case forward clause -/

/-- (b) `feeds and not open -> SignalSubset[s,t]` is the per-case forward clause on the checked
rows, for any feed that is not block→dust (the `not strong` guard of that branch). -/
theorem signalSubset_iff {e : Feed Cell} (hns : ¬ (e.source = .solid ∧ e.sink = .dust)) :
    (X.feeds e → ¬ X.isOpen e → X.SignalSubset e.src e.dst) ↔
      ∀ k, X.checked k → X.feeds e → X.delivered k e → ¬ X.isOpen e → X.powered k e.dst := by
  have hdel := fun k => X.delivered_of_not_strong hns k
  constructor
  · intro h k hk hf hd ho
    exact h hf ho k hk ((hdel k).1 hd)
  · intro h hf ho k hk hp
    exact h k hk hf ((hdel k).2 hp) ho

end Encoded

/-! ## The whole rule, branch by branch -/

/-- The encoding facts the label and class branches rely on (class mode only). -/
structure ClassEncoding (X : Encoded Cell Case Class) (on : Class → Case → Prop)
    (bit : Class → Bit → Prop) : Prop where
  powered : X.ClassPowered on
  oneHot : X.OneHot
  faithful : CodeFaithful on bit
  zero : CodeZero on bit

/-- The clauses rule "건전성" grounds for one `Feeds` tuple `e` that passes the `where` filter. -/
def RuleClauses (fl : SoundFlags) (X : Encoded Cell Case Class) (bit : Class → Bit → Prop)
    (e : Feed Cell) : Prop :=
  match fl.branch e.source e.sink with
  | .busClass => ∀ k, X.feeds e → ¬ X.isOpen e → X.carries e.src k → X.carries e.dst k
  | .busLabel => X.feeds e → ¬ X.isOpen e → X.LabelsMatch bit e.src e.dst
  | .label =>
      if fl.sharePairTests then X.feeds e → ¬ X.isOpen e → X.LabelsMatch bit e.src e.dst
      else ∀ b, X.feeds e → ¬ X.isOpen e → (X.label bit e.src b ↔ X.label bit e.dst b)
  | .subset => X.feeds e → ¬ X.isOpen e → X.SignalSubset e.src e.dst
  | .perCase => ∀ k, X.checked k →
      (X.feeds e → X.delivered k e → ¬ X.isOpen e → X.powered k e.dst) ∧
      (fl.perCaseReverse e.sink = true →
        X.feeds e → X.powered k e.dst → ¬ X.isOpen e → X.delivered k e)

/-- Rule "건전성" as grounded under `fl`: the clauses of every tuple inside the filter. -/
def RuleGrounded (fl : SoundFlags) (X : Encoded Cell Case Class) (bit : Class → Bit → Prop) :
    Prop :=
  ∀ e : Feed Cell, fl.included e.source e.sink = true → RuleClauses fl X bit e

theorem SoundFlags.branch_bus (fl : SoundFlags) (f : Source) (j : Sink)
    (h : fl.branch f j = .busClass ∨ fl.branch f j = .busLabel) :
    f = .dust ∧ j = .dust ∧ fl.rawTruthBits = false := by
  revert h
  obtain ⟨g, m, b, r, c, s⟩ := fl
  cases g <;> cases m <;> cases b <;> cases r <;> cases c <;> cases s <;>
    cases f <;> cases j <;> decide

theorem SoundFlags.branch_label (fl : SoundFlags) (f : Source) (j : Sink)
    (h : fl.branch f j = .label) : fl.rawTruthBits = false ∧ ¬ (f = .solid ∧ j = .dust) := by
  revert h
  obtain ⟨g, m, b, r, c, s⟩ := fl
  cases g <;> cases m <;> cases b <;> cases r <;> cases c <;> cases s <;>
    cases f <;> cases j <;> decide

theorem SoundFlags.branch_subset (fl : SoundFlags) (f : Source) (j : Sink)
    (h : fl.branch f j = .subset) : ¬ (f = .solid ∧ j = .dust) := by
  revert h
  obtain ⟨g, m, b, r, c, s⟩ := fl
  cases g <;> cases m <;> cases b <;> cases r <;> cases c <;> cases s <;>
    cases f <;> cases j <;> decide

theorem SoundFlags.branch_label_flags (fl : SoundFlags) (f : Source) (j : Sink)
    (h : fl.branch f j = .busClass ∨ fl.branch f j = .busLabel ∨ fl.branch f j = .label) :
    (fl.busLabelEquality = true ∨ fl.compactSignalLabels = true) ∧ fl.rawTruthBits = false := by
  revert h
  obtain ⟨g, m, b, r, c, s⟩ := fl
  cases g <;> cases m <;> cases b <;> cases r <;> cases c <;> cases s <;>
    cases f <;> cases j <;> decide

/-- The two ends of a feed have equal power whenever a label or class branch applies. -/
private theorem equal_of_labels {fl : SoundFlags} {X : Encoded Cell Case Class}
    {on : Class → Case → Prop} {bit : Class → Bit → Prop}
    (henc : fl.rawTruthBits = false → ClassEncoding X on bit) {e : Feed Cell}
    (hraw : fl.rawTruthBits = false)
    (hl : X.LabelsMatch bit e.src e.dst) (k : Case) :
    X.powered k e.src ↔ X.powered k e.dst := by
  have he := henc hraw
  exact (Encoded.labelsMatch_iff he.powered he.oneHot he.faithful he.zero e.src e.dst).1 hl k

/--
Every grounding of rule "건전성" implies the per-case statement of its mode on
the checked rows. `hdust` is rule "차 있는 칸만 신호를 실음" for dust (a dust
cell carries a class); both it and `henc` are needed only in class mode, so
raw-truth-bit runs (where an intermediate waveform need not be a class) are
covered without them.
-/
theorem soundnessOn_of_rule {fl : SoundFlags} {X : Encoded Cell Case Class}
    {on : Class → Case → Prop} {bit : Class → Bit → Prop}
    (hr : RuleGrounded fl X bit)
    (henc : fl.rawTruthBits = false → ClassEncoding X on bit)
    (hdust : fl.rawTruthBits = false →
      ∀ e : Feed Cell, X.feeds e → e.source = .dust → ∃ j, X.carries e.src j) :
    X.SoundnessOn X.checked fl.mode := by
  intro e q hq hf ho
  cases hi : fl.included e.source e.sink
  · refine ⟨fun h => ?_, fun h => ?_⟩
    · exact absurd (h.symm.trans hi) (by decide)
    · have : fl.mode.reverse e.source e.sink = false := by
        show (fl.included e.source e.sink && fl.groundsReverse e.source e.sink) = false
        rw [hi]; rfl
      exact absurd (h.symm.trans this) (by decide)
  have hc := hr e hi
  unfold RuleClauses at hc
  have hrev : fl.mode.reverse e.source e.sink = fl.groundsReverse e.source e.sink := by
    show (fl.included e.source e.sink && fl.groundsReverse e.source e.sink) = _
    rw [hi]; rfl
  rw [hrev]
  unfold SoundFlags.groundsReverse
  cases hb : fl.branch e.source e.sink <;> rw [hb] at hc <;> simp only
  · -- busClass
    obtain ⟨hsrc, hsnk, hraw⟩ := fl.branch_bus _ _ (Or.inl hb)
    have hns : ¬ (e.source = .solid ∧ e.sink = .dust) := fun h => by rw [hsrc] at h; cases h.1
    have hdel := X.delivered_of_not_strong hns q
    obtain ⟨j, hj⟩ := hdust hraw e hf hsrc
    have hjt := hc j hf ho hj
    have he := henc hraw
    have heq : X.powered q e.src ↔ X.powered q e.dst := by
      rw [Encoded.powered_of_carries he.powered he.oneHot hj,
        Encoded.powered_of_carries he.powered he.oneHot hjt]
    exact ⟨fun _ hd => heq.1 (hdel.1 hd), fun _ hp => hdel.2 (heq.2 hp)⟩
  · -- busLabel
    obtain ⟨hsrc, _, hraw⟩ := fl.branch_bus _ _ (Or.inr hb)
    have hns : ¬ (e.source = .solid ∧ e.sink = .dust) := fun h => by rw [hsrc] at h; cases h.1
    have hdel := X.delivered_of_not_strong hns q
    have heq := equal_of_labels henc hraw (hc hf ho) q
    exact ⟨fun _ hd => heq.1 (hdel.1 hd), fun _ hp => hdel.2 (heq.2 hp)⟩
  · -- label
    obtain ⟨hraw, hns⟩ := fl.branch_label _ _ hb
    have hdel := X.delivered_of_not_strong hns q
    have hl : X.LabelsMatch bit e.src e.dst := by
      by_cases hs : fl.sharePairTests = true
      · rw [ite_eq_left hs] at hc; exact hc hf ho
      · rw [ite_eq_right hs] at hc; exact fun b => hc b hf ho
    have heq := equal_of_labels henc hraw hl q
    exact ⟨fun _ hd => heq.1 (hdel.1 hd), fun _ hp => hdel.2 (heq.2 hp)⟩
  · -- subset
    have hns := fl.branch_subset _ _ hb
    have hdel := X.delivered_of_not_strong hns q
    exact ⟨fun _ hd => hc hf ho q hq (hdel.1 hd), fun h => by cases h⟩
  · -- perCase
    have h := hc q hq
    exact ⟨fun _ hd => h.1 hf hd ho, fun hm hp => h.2 hm hf hp ho⟩

/--
The converse: the per-case statement of the mode, on the checked rows, gives
back every clause the rule grounds. Label and class clauses speak about all
rows, so this needs every row checked whenever such a branch is in use
(`hall`; those branches exist only in class mode), and distinct class
functions with a class at both dust ends for the class branch.
-/
theorem rule_of_soundnessOn {fl : SoundFlags} {X : Encoded Cell Case Class}
    {on : Class → Case → Prop} {bit : Class → Bit → Prop}
    (hs : X.SoundnessOn X.checked fl.mode)
    (hall : fl.rawTruthBits = false →
      (fl.busLabelEquality = true ∨ fl.compactSignalLabels = true) → ∀ k, X.checked k)
    (henc : fl.rawTruthBits = false → ClassEncoding X on bit)
    (hinj : ∀ j j' : Class, (∀ k, on j k ↔ on j' k) → j = j')
    (hdust : fl.rawTruthBits = false → ∀ e : Feed Cell, X.feeds e → e.source = .dust →
      e.sink = .dust → ∃ j, X.carries e.dst j) :
    RuleGrounded fl X bit := by
  intro e hi
  have hrev : fl.mode.reverse e.source e.sink = fl.groundsReverse e.source e.sink := by
    show (fl.included e.source e.sink && fl.groundsReverse e.source e.sink) = _
    rw [hi]; rfl
  -- In a label or class branch both implications hold on every row.
  have heq : (fl.branch e.source e.sink = .busClass ∨ fl.branch e.source e.sink = .busLabel ∨
      fl.branch e.source e.sink = .label) → ¬ (e.source = .solid ∧ e.sink = .dust) →
      X.feeds e → ¬ X.isOpen e → ∀ k, X.powered k e.src ↔ X.powered k e.dst := by
    intro hb hns hf ho k
    have ⟨hflags, hraw⟩ := fl.branch_label_flags _ _ hb
    have hk := hall hraw hflags k
    have hgr : fl.groundsReverse e.source e.sink = true := by
      unfold SoundFlags.groundsReverse
      rcases hb with h | h | h <;> rw [h]
    have h := hs e k hk hf ho
    rw [hrev] at h
    have hdel := X.delivered_of_not_strong hns k
    exact ⟨fun hp => h.1 hi (hdel.2 hp), fun hp => hdel.1 (h.2 hgr hp)⟩
  unfold RuleClauses
  cases hb : fl.branch e.source e.sink <;> simp only
  · -- busClass
    obtain ⟨hsrc, hsnk, hraw⟩ := fl.branch_bus _ _ (Or.inl hb)
    have hns : ¬ (e.source = .solid ∧ e.sink = .dust) := fun h => by rw [hsrc] at h; cases h.1
    intro k hf ho hk
    have he := henc hraw
    obtain ⟨j, hj⟩ := hdust hraw e hf hsrc hsnk
    have hpow := heq (Or.inl hb) hns hf ho
    have : k = j := hinj k j fun q => by
      rw [← Encoded.powered_of_carries he.powered he.oneHot hk,
        ← Encoded.powered_of_carries he.powered he.oneHot hj]
      exact hpow q
    exact this ▸ hj
  · -- busLabel
    obtain ⟨hsrc, _, hraw⟩ := fl.branch_bus _ _ (Or.inr hb)
    have hns : ¬ (e.source = .solid ∧ e.sink = .dust) := fun h => by rw [hsrc] at h; cases h.1
    intro hf ho
    have he := henc hraw
    exact (Encoded.labelsMatch_iff he.powered he.oneHot he.faithful he.zero _ _).2
      (heq (Or.inr (Or.inl hb)) hns hf ho)
  · -- label
    obtain ⟨hraw, hns⟩ := fl.branch_label _ _ hb
    have he := henc hraw
    have hl : X.feeds e → ¬ X.isOpen e → X.LabelsMatch bit e.src e.dst := fun hf ho =>
      (Encoded.labelsMatch_iff he.powered he.oneHot he.faithful he.zero _ _).2
        (heq (Or.inr (Or.inr hb)) hns hf ho)
    split
    · exact hl
    · exact fun b hf ho => hl hf ho b
  · -- subset
    have hns := fl.branch_subset _ _ hb
    intro hf ho k hk hp
    have h := hs e k hk hf ho
    exact h.1 hi ((X.delivered_of_not_strong hns k).2 hp)
  · -- perCase
    intro k hk
    have hgr : fl.groundsReverse e.source e.sink = fl.perCaseReverse e.sink := by
      unfold SoundFlags.groundsReverse; rw [hb]
    refine ⟨fun hf hd ho => (hs e k hk hf ho).1 hi hd, fun hm hf hp ho => ?_⟩
    have h := (hs e k hk hf ho).2
    rw [hrev, hgr] at h
    exact h hm hp

/-- Rule "건전성" and its mode are one-to-one under the encoding hypotheses. -/
theorem rule_iff_soundnessOn {fl : SoundFlags} {X : Encoded Cell Case Class}
    {on : Class → Case → Prop} {bit : Class → Bit → Prop}
    (hall : fl.rawTruthBits = false →
      (fl.busLabelEquality = true ∨ fl.compactSignalLabels = true) → ∀ k, X.checked k)
    (henc : fl.rawTruthBits = false → ClassEncoding X on bit)
    (hinj : ∀ j j' : Class, (∀ k, on j k ↔ on j' k) → j = j')
    (hsrc : fl.rawTruthBits = false →
      ∀ e : Feed Cell, X.feeds e → e.source = .dust → ∃ j, X.carries e.src j)
    (hdst : fl.rawTruthBits = false → ∀ e : Feed Cell, X.feeds e → e.source = .dust →
      e.sink = .dust → ∃ j, X.carries e.dst j) :
    RuleGrounded fl X bit ↔ X.SoundnessOn X.checked fl.mode :=
  ⟨fun hr => soundnessOn_of_rule hr henc hsrc, fun hs => rule_of_soundnessOn hs hall henc hinj hdst⟩

/-! ## The torch rule -/

/-- The flags of rule "토치는 받침 블록의 반대". -/
structure TorchFlags where
  /-- `grouped_torch_truth` (set by `refine_torch_functions`): the rsdsl grounds nothing and
  the native emitter appends class-to-complement implications instead. -/
  groupedTorchTruth : Bool := false
  compactSignalLabels : Bool := false
  rawTruthBits : Bool := false
  deriving DecidableEq, Repr

/-- What the rsdsl torch rule grounds (its `Stage` part is not electrical and is left out). -/
def TorchClauses (tf : TorchFlags) (X : Encoded Cell Case Class) (bit : Class → Bit → Prop)
    (T : Torches Cell) : Prop :=
  if tf.groupedTorchTruth then True
  else if tf.compactSignalLabels && !tf.rawTruthBits then
    ∀ t, T.torch t → ∀ b, (X.label bit t b ↔ ¬ X.label bit (T.support t) b)
  else
    ∀ t k, X.checked k → T.torch t → (X.powered k t ↔ ¬ X.powered k (T.support t))

/-- Without `grouped_torch_truth` the rsdsl torch rule gives `TorchRule` on the checked rows. -/
theorem torchRuleOn_of_clauses {tf : TorchFlags} {X : Encoded Cell Case Class}
    {on : Class → Case → Prop} {bit : Class → Bit → Prop} {T : Torches Cell}
    (h : TorchClauses tf X bit T) (hg : tf.groupedTorchTruth = false)
    (henc : tf.rawTruthBits = false → ClassEncoding X on bit)
    (hc : CodeComplement on bit) (hfull : CodeFull on bit)
    (hb : Nonempty Bit) (hk : Nonempty Case) :
    TorchRuleOn X.toElectrical T X.checked := by
  unfold TorchClauses at h
  rw [ite_eq_right (by rw [hg]; decide)] at h
  intro t q _ ht
  by_cases hl : (tf.compactSignalLabels && !tf.rawTruthBits) = true
  · rw [ite_eq_left hl] at h
    have hraw : tf.rawTruthBits = false := by
      cases hr : tf.rawTruthBits
      · rfl
      · rw [hr] at hl; simp at hl
    have he := henc hraw
    exact (Encoded.labelComplement_iff he.powered he.oneHot hc hfull hb hk t (T.support t)).1
      (h t ht) q
  · rw [ite_eq_right hl] at h
    exact h t q (by assumption) ht

/--
The native clauses of `refine_torch_functions` (`dsl.rs`): for every class `k`
that is on in some row, a torch carrying `k` has a support carrying the
complement function (the clause is `[-torch, -class]` when the vocabulary has
no complement).
-/
def GroupedTorch (X : Encoded Cell Case Class) (on : Class → Case → Prop) (T : Torches Cell) :
    Prop :=
  ∀ t k, T.torch t → X.carries t k → (∃ q, on k q) →
    ∃ j, (∀ q, on j q ↔ ¬ on k q) ∧ X.carries (T.support t) j

/--
The native grouped torch clauses are `TorchRule` on every row, given rule
"토치는 반드시 꺼짐이 아닌 신호" (`htorch`) and a class on every support
(a support is a block, and filled cells carry a class).
-/
theorem torchRule_iff_grouped {X : Encoded Cell Case Class} {on : Class → Case → Prop}
    {T : Torches Cell} (hp : X.ClassPowered on) (h1 : X.OneHot)
    (htorch : ∀ t, T.torch t → ∃ k, X.carries t k ∧ ∃ q, on k q)
    (hsup : ∀ t, T.torch t → ∃ j, X.carries (T.support t) j) :
    GroupedTorch X on T ↔ TorchRule X.toElectrical T := by
  constructor
  · intro hg t q ht
    obtain ⟨k, hk, hon⟩ := htorch t ht
    obtain ⟨j, hj, hjs⟩ := hg t k ht hk hon
    rw [Encoded.powered_of_carries hp h1 hk, Encoded.powered_of_carries hp h1 hjs]
    exact ⟨fun h hn => (hj q).1 hn h, fun h => Classical.byContradiction fun hn => h ((hj q).2 hn)⟩
  · intro hr t k ht hk _
    obtain ⟨j, hj⟩ := hsup t ht
    refine ⟨j, fun q => ?_, hj⟩
    have := hr t q ht
    rw [Encoded.powered_of_carries hp h1 hk, Encoded.powered_of_carries hp h1 hj] at this
    exact ⟨fun h hn => (this.1 hn) h, fun h => Classical.byContradiction fun hn => h (this.2 hn)⟩

/-! ## (c) Raw truth bits -/

/-- `RawClass[c, j] := raw_truth_bits and not Kind[c] is Air and all(Powered[k,c] <-> on(j,k) for k: Case)`. -/
def RawClass (E : Electrical Cell Case) (air : Cell → Prop) (on : Class → Case → Prop)
    (c : Cell) (j : Class) : Prop :=
  ¬ air c ∧ ∀ k, E.powered k c ↔ on j k

/-- `Labelled` on the cells `S` only. -/
def LabelledOn (E : Electrical Cell Case) (on : Class → Case → Prop) (sig : Cell → Class)
    (S : Cell → Prop) : Prop :=
  ∀ q c, S c → (E.powered q c ↔ on (sig c) q)

/-- (c) A cell that carries a class in raw mode is labelled by it. -/
theorem labelledOn_of_rawClass {E : Electrical Cell Case} {air : Cell → Prop}
    {on : Class → Case → Prop} {sig : Cell → Class} {S : Cell → Prop}
    (h : ∀ c, S c → RawClass E air on c (sig c)) : LabelledOn E on sig S :=
  fun q c hc => (h c hc).2 q

/-- Conversely a labelled filled cell carries its class. -/
theorem rawClass_of_labelledOn {E : Electrical Cell Case} {air : Cell → Prop}
    {on : Class → Case → Prop} {sig : Cell → Class} {S : Cell → Prop}
    (h : LabelledOn E on sig S) (hair : ∀ c, S c → ¬ air c) :
    ∀ c, S c → RawClass E air on c (sig c) :=
  fun c hc => ⟨hair c hc, fun q => h q c hc⟩

/-- (c) When every cell carries a class, raw mode gives the `Labelled` of `Phi.lean`. -/
theorem labelled_of_rawClass {E : Electrical Cell Case} {air : Cell → Prop}
    {on : Class → Case → Prop} {sig : Cell → Class}
    (h : ∀ c, RawClass E air on c (sig c)) : Labelled E on sig :=
  fun q c => (h c).2 q

/-- In raw mode `Carries` is one-hot for free once class functions are distinct. -/
theorem rawClass_oneHot {E : Electrical Cell Case} {air : Cell → Prop}
    {on : Class → Case → Prop} (hinj : ∀ j j' : Class, (∀ k, on j k ↔ on j' k) → j = j')
    (c : Cell) (j j' : Class) (h : RawClass E air on c j) (h' : RawClass E air on c j') : j = j' :=
  hinj j j' fun k => (h.2 k).symm.trans (h'.2 k)

/-- L1 in raw mode, between two cells that carry classes, on the rows soundness covers. -/
theorem L1_rawClass {E : Electrical Cell Case} {m : Mode} {rows : Case → Prop}
    {air : Cell → Prop} {on : Class → Case → Prop}
    (hs : E.SoundnessOn rows m) {e : Feed Cell} (hf : E.feeds e) (hj : e.sink = .solid)
    (hm : m.forward e.source .solid = true) {a b : Class}
    (ha : RawClass E air on e.src a) (hb : RawClass E air on e.dst b) :
    ∀ q, rows q → on a q → on b q := by
  intro q hq hon
  have hr := (E.soundnessOn_iff_restrict rows m).1 hs
  have := L1_power hr hf hj hm ⟨q, hq⟩ ((ha.2 q).2 hon)
  exact (hb.2 q).1 this

/-- L2 in raw mode, between two cells that carry classes, on the rows soundness covers. -/
theorem L2_rawClass {E : Electrical Cell Case} {m : Mode} {rows : Case → Prop}
    {air : Cell → Prop} {on : Class → Case → Prop}
    (hs : E.SoundnessOn rows m) {e : Feed Cell} (he : E.EqEdge e)
    (hfw : m.forward e.source e.sink = true) (hrv : m.reverse e.source e.sink = true)
    {a b : Class} (ha : RawClass E air on e.src a) (hb : RawClass E air on e.dst b) :
    ∀ q, rows q → (on a q ↔ on b q) := by
  intro q hq
  have hr := (E.soundnessOn_iff_restrict rows m).1 hs
  have := L2_power hr he hfw hrv ⟨q, hq⟩
  rw [← ha.2 q, ← hb.2 q]
  exact this

/-- A raw layout with one cell whose waveform (`¬a`) is not in the vocabulary
`{unpowered, a}`: the cell is on exactly in the row where `a` is off. -/
def rawExample : Electrical Unit Bool where
  feeds _ := False
  powered q _ := q = false
  strong _ _ := False
  cut _ _ := False

/-- The vocabulary of `rawExample`: class `false` is unpowered, class `true` is input `a`. -/
def rawExampleOn (j : Bool) (q : Bool) : Prop := j = true ∧ q = true

/-- (c) A total `Labelled` does not follow from raw truth bits: an intermediate
signal need not equal any named class. -/
theorem raw_not_labelled : ¬ ∃ sig : Unit → Bool, Labelled rawExample rawExampleOn sig := by
  intro ⟨sig, h⟩
  have := (h false ()).1 rfl
  exact absurd this.2 (by decide)

end RedstoneFormal
