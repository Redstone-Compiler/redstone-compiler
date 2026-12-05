import RedstoneFormal.Lemmas

/-!
# Configuration modes of rule "건전성"

`exact_placer.rsdsl` rule
"건전성: 원천이 켜지면 받는 쪽도 켜짐 (가루·리피터는 원천과 똑같은 신호)"
grounds different implications depending on six flags. This file computes,
for every flag combination, which `(source, sink)` kinds get the forward
implication (source on ⇒ sink on) and which also get the reverse one, as a
`Mode` (`SoundFlags.mode`). The computation follows the rule text:

```text
forall (s, t, f, to) in Feeds where not graph_mask_power or to == RepeaterSink
       or (to == DustSink and (not merged_dust() or (bus_label_equality and f == FromDust))) {
    if bus_label_equality and not raw_truth_bits and f == FromDust and to == DustSink { … }  -- busClass / busLabel
    else if compact_signal_labels and not raw_truth_bits and not strong and
            (to == RepeaterSink or (to == DustSink and not merged_dust())) { … }          -- label
    else if share_pair_tests and not strong and
            (to == SolidSink or (to == DustSink and merged_dust())) { … }                 -- subset
    else { forall k … forward; reverse if to == RepeaterSink or (to == DustSink and not merged_dust()) }
}
```

`Encoding.lean` proves that each branch encodes exactly the implications
listed here (under explicit encoding hypotheses). This file then decides,
for every existing lemma, in which modes it is implied:

* `L1Kind_implied_iff`, `C12Kind_implied_iff`: L1/C12 for feeds of source
  kind `f` are implied by `Soundness m` for every geometry **iff**
  `m.forward f .solid`. In `graph_mask_power` mode no solid sink is grounded,
  so both fail (`graphMask_L1_fails`, `graphMask_C12_fails`).
* `L2Kind_implied_iff`, `C04Kind_implied_iff`: L2/C04 for an eligible kind
  `(f, j)` are implied iff both implications are grounded.

"Implied for every geometry" quantifies over arbitrary `feeds`. A geometric
fact can restore a lemma the mode alone does not imply: `L2_dust_symm` uses
the bidirectional dust feeds of the rsdsl rule "가루 ↔ 옆 가루".

`SoundnessOn rows m` restricts the rule to the truth rows the solver checks
(`CheckCase[k] and not omitted_electrical(k)`); it is `Soundness` of the
restricted `Electrical` (`soundnessOn_iff_restrict`), so every lemma above
holds on exactly the checked rows and says nothing about the others.
-/

namespace RedstoneFormal

/-! ## Flags and the mode they select -/

/-- The configuration flags that decide how rule "건전성" is grounded. -/
structure SoundFlags where
  /-- `graph_mask_power` -/
  graphMaskPower : Bool := false
  /-- `merged_dust()` = `case_rank_levels > 0 or lazy_dust_merge` -/
  mergedDust : Bool := false
  /-- `bus_label_equality` -/
  busLabelEquality : Bool := false
  /-- `raw_truth_bits` -/
  rawTruthBits : Bool := false
  /-- `compact_signal_labels` -/
  compactSignalLabels : Bool := false
  /-- `share_pair_tests` -/
  sharePairTests : Bool := false
  deriving DecidableEq, Repr

/-- Which branch of the rule body a feed kind takes. -/
inductive Branch where
  /-- `bus_label_equality`, classes: `Sig[s] is Carry(k) -> Sig[t] is Carry(k)` for every `k`. -/
  | busClass
  /-- `bus_label_equality` with `compact_signal_labels`: `LabelsMatch[s,t]`. -/
  | busLabel
  /-- `compact_signal_labels` (shared or per bit): `Label[s,b] <-> Label[t,b]`. -/
  | label
  /-- `share_pair_tests` on solid or merged dust sinks: `SignalSubset[s,t]`. -/
  | subset
  /-- Per-case clauses on the checked rows. -/
  | perCase
  deriving DecidableEq, Repr

namespace SoundFlags

variable (fl : SoundFlags)

/-- `strong = f == FromSolid and to == DustSink`. -/
def strong (f : Source) (j : Sink) : Bool := f == .solid && j == .dust

/-- The rule's `where` filter: is a feed of this kind grounded at all? -/
def included (f : Source) (j : Sink) : Bool :=
  !fl.graphMaskPower || j == .repeater ||
    (j == .dust && (!fl.mergedDust || (fl.busLabelEquality && f == .dust)))

/-- The per-case reverse guard: `to == RepeaterSink or (to == DustSink and not merged_dust())`. -/
def perCaseReverse (j : Sink) : Bool :=
  j == .repeater || (j == .dust && !fl.mergedDust)

/-- The `if`/`else if` chain of the rule body. -/
def branch (f : Source) (j : Sink) : Branch :=
  if fl.busLabelEquality && !fl.rawTruthBits && f == .dust && j == .dust then
    if fl.compactSignalLabels then .busLabel else .busClass
  else if fl.compactSignalLabels && !fl.rawTruthBits && !strong f j && fl.perCaseReverse j then
    .label
  else if fl.sharePairTests && !strong f j && (j == .solid || (j == .dust && fl.mergedDust)) then
    .subset
  else .perCase

/-- Whether the branch taken by `(f, j)` also forces the reverse implication. -/
def groundsReverse (f : Source) (j : Sink) : Bool :=
  match fl.branch f j with
  | .busClass | .busLabel | .label => true
  | .subset => false
  | .perCase => fl.perCaseReverse j

/--
The mode the flags select. Every branch grounds the forward implication, so
`forward` is the `where` filter; `reverse` also depends on the branch.
-/
def mode : Mode where
  forward f j := fl.included f j
  reverse f j := fl.included f j && fl.groundsReverse f j

end SoundFlags

/--
Closed form of the mode table. `compact_signal_labels` and `share_pair_tests`
do not occur: they change the encoding, never the grounded implications.
-/
theorem SoundFlags.mode_spec (fl : SoundFlags) (f : Source) (j : Sink) :
    fl.mode.forward f j = fl.included f j ∧
    fl.mode.reverse f j =
      (fl.included f j &&
        (j == .repeater || (j == .dust && !fl.mergedDust) ||
          (fl.busLabelEquality && !fl.rawTruthBits && f == .dust && j == .dust))) := by
  refine ⟨rfl, ?_⟩
  obtain ⟨g, m, b, r, c, s⟩ := fl
  cases g <;> cases m <;> cases b <;> cases r <;> cases c <;> cases s <;>
    cases f <;> cases j <;> rfl

/-- The six flags only enter the mode through `graph_mask_power`, `merged_dust()`,
`bus_label_equality` and `raw_truth_bits`. -/
theorem SoundFlags.mode_encoding_independent (fl : SoundFlags) (c s : Bool) :
    ({ fl with compactSignalLabels := c, sharePairTests := s } : SoundFlags).mode = fl.mode := by
  obtain ⟨g, m, b, r, c', s'⟩ := fl
  unfold SoundFlags.mode
  congr 1 <;> funext f j <;>
    cases g <;> cases m <;> cases b <;> cases r <;> cases c <;> cases s <;> cases c' <;> cases s' <;>
      cases f <;> cases j <;> rfl

/-! ## Named modes -/

/-- `bus_label_equality` with merged dust (classes or compact labels): dust→dust keeps both
implications through label equality; other dust sinks are ORs. -/
def Mode.busLabel : Mode where
  forward _ _ := true
  reverse f j := j == .repeater || (f == .dust && j == .dust)

/-- `graph_mask_power` (which Rust only accepts with `lazy_dust_merge`): only repeater
sinks are grounded. Solid and dust sinks rely on native source-mask clauses. -/
def Mode.graphMask : Mode where
  forward _ j := j == .repeater
  reverse _ j := j == .repeater

/-- `graph_mask_power` with `bus_label_equality`: dust→dust is grounded as label equality. -/
def Mode.graphMaskBus : Mode where
  forward f j := j == .repeater || (f == .dust && j == .dust)
  reverse f j := j == .repeater || (f == .dust && j == .dust)

namespace SoundFlags

/-- Every guard active, no optional encoding: the documented model. -/
def formula : SoundFlags := {}
/-- `case_rank_levels > 0` or `lazy_dust_merge`. -/
def merged : SoundFlags := { mergedDust := true }
def busLabel : SoundFlags := { mergedDust := true, busLabelEquality := true }
def graphMask : SoundFlags := { graphMaskPower := true, mergedDust := true }
def graphMaskBus : SoundFlags :=
  { graphMaskPower := true, mergedDust := true, busLabelEquality := true }

end SoundFlags

private theorem mode_ext {m m' : Mode}
    (hf : ∀ f j, m.forward f j = m'.forward f j) (hr : ∀ f j, m.reverse f j = m'.reverse f j) :
    m = m' := by
  cases m; cases m'
  congr 1 <;> funext f j
  · exact hf f j
  · exact hr f j

theorem SoundFlags.formula_mode : SoundFlags.formula.mode = Mode.formula :=
  mode_ext (by intro f j; cases f <;> cases j <;> rfl) (by intro f j; cases f <;> cases j <;> rfl)

theorem SoundFlags.merged_mode : SoundFlags.merged.mode = Mode.mergedDust :=
  mode_ext (by intro f j; cases f <;> cases j <;> rfl) (by intro f j; cases f <;> cases j <;> rfl)

theorem SoundFlags.busLabel_mode : SoundFlags.busLabel.mode = Mode.busLabel :=
  mode_ext (by intro f j; cases f <;> cases j <;> rfl) (by intro f j; cases f <;> cases j <;> rfl)

theorem SoundFlags.graphMask_mode : SoundFlags.graphMask.mode = Mode.graphMask :=
  mode_ext (by intro f j; cases f <;> cases j <;> rfl) (by intro f j; cases f <;> cases j <;> rfl)

theorem SoundFlags.graphMaskBus_mode : SoundFlags.graphMaskBus.mode = Mode.graphMaskBus :=
  mode_ext (by intro f j; cases f <;> cases j <;> rfl) (by intro f j; cases f <;> cases j <;> rfl)

/-- Without merged dust the other flags do not matter: the mode is `Mode.formula`. -/
theorem SoundFlags.mode_of_unmerged (fl : SoundFlags)
    (hg : fl.graphMaskPower = false) (hm : fl.mergedDust = false) : fl.mode = Mode.formula := by
  obtain ⟨g, m, b, r, c, s⟩ := fl
  cases hg; cases hm
  apply mode_ext <;> intro f j <;>
    cases b <;> cases r <;> cases c <;> cases s <;> cases f <;> cases j <;> rfl

/-- `raw_truth_bits` disables the label branch, so merged dust with bus equality falls back
to the OR semantics of `Mode.mergedDust`. -/
theorem SoundFlags.mode_raw_bus :
    ({ mergedDust := true, busLabelEquality := true, rawTruthBits := true } : SoundFlags).mode
      = Mode.mergedDust :=
  mode_ext (by intro f j; cases f <;> cases j <;> rfl) (by intro f j; cases f <;> cases j <;> rfl)

/-! ## Mode order -/

/-- `m ≤ m'`: every implication `m` grounds, `m'` grounds too. -/
def Mode.le (m m' : Mode) : Prop :=
  ∀ f j, (m.forward f j = true → m'.forward f j = true) ∧
    (m.reverse f j = true → m'.reverse f j = true)

variable {Cell Case : Type}

theorem Electrical.soundness_mono {E : Electrical Cell Case} {m m' : Mode}
    (hle : Mode.le m m') (hs : E.Soundness m') : E.Soundness m := by
  intro e q hf ho
  have h := hs e q hf ho
  exact ⟨fun hm => h.1 ((hle _ _).1 hm), fun hm => h.2 ((hle _ _).2 hm)⟩

theorem Mode.graphMask_le_graphMaskBus : Mode.le Mode.graphMask Mode.graphMaskBus := by
  intro f j; cases f <;> cases j <;> decide

theorem Mode.graphMaskBus_le_busLabel : Mode.le Mode.graphMaskBus Mode.busLabel := by
  intro f j; cases f <;> cases j <;> decide

theorem Mode.mergedDust_le_busLabel : Mode.le Mode.mergedDust Mode.busLabel := by
  intro f j; cases f <;> cases j <;> decide

theorem Mode.busLabel_le_formula : Mode.le Mode.busLabel Mode.formula := by
  intro f j; cases f <;> cases j <;> decide

/-! ## Checked rows -/

/-- Rule "건전성" restricted to the rows `rows` (`CheckCase[k] and not omitted_electrical(k)`). -/
def Electrical.SoundnessOn (E : Electrical Cell Case) (rows : Case → Prop) (m : Mode) : Prop :=
  ∀ (e : Feed Cell) (q : Case), rows q → E.feeds e → ¬ E.isOpen e →
    (m.forward e.source e.sink = true → E.delivered q e → E.powered q e.dst) ∧
    (m.reverse e.source e.sink = true → E.powered q e.dst → E.delivered q e)

/-- The same layout, looked at only on the rows `rows`. -/
def Electrical.restrict (E : Electrical Cell Case) (rows : Case → Prop) :
    Electrical Cell {q // rows q} where
  feeds := E.feeds
  powered q c := E.powered q.1 c
  strong q c := E.strong q.1 c
  cut := E.cut

theorem Electrical.soundnessOn_iff_restrict (E : Electrical Cell Case) (rows : Case → Prop)
    (m : Mode) : E.SoundnessOn rows m ↔ (E.restrict rows).Soundness m := by
  constructor
  · intro h e q hf ho
    exact h e q.1 q.2 hf ho
  · intro h e q hq hf ho
    exact h e ⟨q, hq⟩ hf ho

theorem Electrical.soundness_iff_on_all (E : Electrical Cell Case) (m : Mode) :
    E.Soundness m ↔ E.SoundnessOn (fun _ => True) m :=
  ⟨fun h e q _ hf ho => h e q hf ho, fun h e q hf ho => h e q trivial hf ho⟩

/-- Rule "토치는 받침 블록의 반대" restricted to the rows `rows`. -/
def TorchRuleOn (E : Electrical Cell Case) (T : Torches Cell) (rows : Case → Prop) : Prop :=
  ∀ (t : Cell) (q : Case), rows q → T.torch t → (E.powered q t ↔ ¬ E.powered q (T.support t))

theorem torchRuleOn_iff_restrict (E : Electrical Cell Case) (T : Torches Cell)
    (rows : Case → Prop) : TorchRuleOn E T rows ↔ TorchRule (E.restrict rows) T :=
  ⟨fun h t q ht => h t q.1 q.2 ht, fun h t q hq ht => h t ⟨q, hq⟩ ht⟩

/-- Example of the transfer: C12 holds on every checked row and is silent elsewhere. -/
theorem C12_on {E : Electrical Cell Case} {T : Torches Cell} {m : Mode} {rows : Case → Prop}
    (hs : E.SoundnessOn rows m) (ht : TorchRuleOn E T rows)
    {t : Cell} (htorch : T.torch t)
    {e : Feed Cell} (hf : E.feeds e) (hj : e.sink = .solid) (hd : e.dst = T.support t)
    (hm : m.forward e.source .solid = true) (q : Case) (hq : rows q) :
    ¬ (E.powered q t ∧ E.powered q e.src) :=
  C12 ((E.soundnessOn_iff_restrict rows m).1 hs) ((torchRuleOn_iff_restrict E T rows).1 ht)
    htorch hf hj hd hm ⟨q, hq⟩

/-! ## Lemmas by feed kind, and exactly when the mode implies them -/

/-- L1 for feeds of source kind `f` into a solid. -/
def L1Kind (f : Source) (E : Electrical Cell Case) : Prop :=
  ∀ (e : Feed Cell) (q : Case), E.feeds e → e.source = f → e.sink = .solid →
    E.powered q e.src → E.powered q e.dst

/-- L2 for `EqEdge`s of kind `(f, j)`. -/
def L2Kind (f : Source) (j : Sink) (E : Electrical Cell Case) : Prop :=
  ∀ (e : Feed Cell) (q : Case), E.EqEdge e → e.source = f → e.sink = j →
    (E.powered q e.src ↔ E.powered q e.dst)

/-- C04 for two `EqEdge`s of kind `(f, j)` into the same cell. -/
def C04Kind (f : Source) (j : Sink) (E : Electrical Cell Case) : Prop :=
  ∀ (e₁ e₂ : Feed Cell) (q : Case), E.EqEdge e₁ → E.EqEdge e₂ → e₁.dst = e₂.dst →
    e₁.source = f → e₁.sink = j → e₂.source = f → e₂.sink = j →
    (E.powered q e₁.src ↔ E.powered q e₂.src)

/-- C12 for feeds of source kind `f` into a torch's support. -/
def C12Kind (f : Source) (E : Electrical Cell Case) (T : Torches Cell) : Prop :=
  ∀ (t : Cell) (e : Feed Cell) (q : Case), T.torch t → E.feeds e → e.source = f →
    e.sink = .solid → e.dst = T.support t → ¬ (E.powered q t ∧ E.powered q e.src)

/-- A two-cell layout with one feed `false → true` of kind `(f, j)` and no cut. -/
def twoCell (f : Source) (j : Sink) (srcOn dstOn : Prop) : Electrical Bool Unit where
  feeds e := e = ⟨false, true, f, j⟩
  powered _ c := if c then dstOn else srcOn
  strong _ _ := False
  cut _ _ := False

theorem twoCell_sound {f : Source} {j : Sink} {m : Mode} {srcOn dstOn : Prop}
    (hns : ¬ (f = .solid ∧ j = .dust))
    (hfw : m.forward f j = true → srcOn → dstOn)
    (hrv : m.reverse f j = true → dstOn → srcOn) :
    (twoCell f j srcOn dstOn).Soundness m := by
  intro e q hf _
  subst hf
  have hdel : (twoCell f j srcOn dstOn).delivered q ⟨false, true, f, j⟩ ↔ srcOn := by
    unfold Electrical.delivered
    simp only [hns, ite_false]
    simp [twoCell]
  refine ⟨fun hm hd => ?_, fun hm hp => hdel.2 (hrv hm ?_)⟩
  · show (if true = true then dstOn else srcOn)
    simpa using hfw hm (hdel.1 hd)
  · simpa [twoCell] using hp

theorem L1Kind_of_forward {m : Mode} {f : Source} (hm : m.forward f .solid = true)
    {E : Electrical Cell Case} (hs : E.Soundness m) : L1Kind f E := by
  intro e q hf hsrc hj hp
  exact L1_power hs hf hj (hsrc ▸ hm) q hp

/-- L1 for kind `f` is implied for every geometry exactly when the mode grounds `f → solid`. -/
theorem L1Kind_implied_iff (m : Mode) (f : Source) :
    (∀ (Cell Case : Type) (E : Electrical Cell Case), E.Soundness m → L1Kind f E) ↔
      m.forward f .solid = true := by
  constructor
  · intro h
    cases hm : m.forward f .solid
    · exfalso
      have hns : ¬ (f = .solid ∧ Sink.solid = .dust) := fun hc => by cases hc.2
      have hs : (twoCell f .solid True False).Soundness m :=
        twoCell_sound hns (fun hf => by rw [hm] at hf; cases hf) (fun _ h => h.elim)
      have := h _ _ _ hs ⟨false, true, f, .solid⟩ () rfl rfl rfl trivial
      simp [twoCell] at this
    · rfl
  · intro hm Cell Case E hs
    exact L1Kind_of_forward hm hs

/-- L2 for an eligible kind is implied for every geometry exactly when both implications are. -/
theorem L2Kind_implied_iff (m : Mode) (f : Source) (j : Sink)
    (hj : j ≠ .solid) (hns : ¬ (f = .solid ∧ j = .dust)) :
    (∀ (Cell Case : Type) (E : Electrical Cell Case), E.Soundness m → L2Kind f j E) ↔
      (m.forward f j = true ∧ m.reverse f j = true) := by
  constructor
  · intro h
    have eq : ∀ srcOn dstOn : Prop, (twoCell f j srcOn dstOn).Soundness m →
        (srcOn ↔ dstOn) := by
      intro srcOn dstOn hs
      have he : (twoCell f j srcOn dstOn).EqEdge ⟨false, true, f, j⟩ :=
        ⟨rfl, hj, hns, fun h => h⟩
      have := h _ _ _ hs ⟨false, true, f, j⟩ () he rfl rfl
      simpa [twoCell] using this
    constructor
    · cases hm : m.forward f j
      · exfalso
        have hs := twoCell_sound (m := m) (srcOn := True) (dstOn := False) hns
          (fun hf => by rw [hm] at hf; cases hf) (fun _ h => h.elim)
        exact (eq _ _ hs).1 trivial
      · rfl
    · cases hm : m.reverse f j
      · exfalso
        have hs := twoCell_sound (m := m) (srcOn := False) (dstOn := True) hns
          (fun _ h => h.elim) (fun hr => by rw [hm] at hr; cases hr)
        exact (eq _ _ hs).2 trivial
      · rfl
  · intro ⟨hfw, hrv⟩ Cell Case E hs e q he hsrc hsnk
    subst hsrc hsnk
    exact L2_power hs he hfw hrv q

/-- Three cells for the C04 and C12 counterexamples. -/
inductive Tri where
  | a
  | b
  | c
  deriving DecidableEq

/-- Two feeds `a → c` and `b → c` of kind `(f, j)`. -/
def twoIntoOne (f : Source) (j : Sink) (aOn bOn cOn : Prop) : Electrical Tri Unit where
  feeds e := (e = ⟨.a, .c, f, j⟩ ∨ e = ⟨.b, .c, f, j⟩)
  powered _ x := match x with
    | .a => aOn
    | .b => bOn
    | .c => cOn
  strong _ _ := False
  cut _ _ := False

theorem twoIntoOne_sound {f : Source} {j : Sink} {m : Mode} {aOn bOn cOn : Prop}
    (hns : ¬ (f = .solid ∧ j = .dust))
    (hfw : m.forward f j = true → (aOn ∨ bOn) → cOn)
    (hrv : m.reverse f j = true → cOn → aOn ∧ bOn) :
    (twoIntoOne f j aOn bOn cOn).Soundness m := by
  intro e q hf _
  have hdel : ∀ e : Feed Tri, e.source = f → e.sink = j →
      ((twoIntoOne f j aOn bOn cOn).delivered q e ↔
        (twoIntoOne f j aOn bOn cOn).powered q e.src) := by
    intro e hs hk
    unfold Electrical.delivered
    rw [hs, hk]
    simp [hns]
  rcases hf with h | h <;> subst h
  · refine ⟨fun hm hd => hfw hm (Or.inl ((hdel _ rfl rfl).1 hd)),
      fun hm hp => (hdel _ rfl rfl).2 (hrv hm hp).1⟩
  · refine ⟨fun hm hd => hfw hm (Or.inr ((hdel _ rfl rfl).1 hd)),
      fun hm hp => (hdel _ rfl rfl).2 (hrv hm hp).2⟩

/-- C04 for an eligible kind is implied for every geometry exactly when both implications are. -/
theorem C04Kind_implied_iff (m : Mode) (f : Source) (j : Sink)
    (hj : j ≠ .solid) (hns : ¬ (f = .solid ∧ j = .dust)) :
    (∀ (Cell Case : Type) (E : Electrical Cell Case), E.Soundness m → C04Kind f j E) ↔
      (m.forward f j = true ∧ m.reverse f j = true) := by
  constructor
  · intro h
    have eq : ∀ aOn bOn cOn : Prop, (twoIntoOne f j aOn bOn cOn).Soundness m → (aOn ↔ bOn) := by
      intro aOn bOn cOn hs
      have he : ∀ x : Tri, (twoIntoOne f j aOn bOn cOn).feeds ⟨x, .c, f, j⟩ →
          (twoIntoOne f j aOn bOn cOn).EqEdge ⟨x, .c, f, j⟩ :=
        fun x hx => ⟨hx, hj, hns, fun h => h⟩
      have := h _ _ _ hs ⟨.a, .c, f, j⟩ ⟨.b, .c, f, j⟩ ()
        (he .a (Or.inl rfl)) (he .b (Or.inr rfl)) rfl rfl rfl rfl rfl
      simpa [twoIntoOne] using this
    constructor
    · cases hm : m.forward f j
      · exfalso
        -- `a` on, `b` and `c` off: nothing forward is required, `c` is off.
        have hs := twoIntoOne_sound (m := m) (aOn := True) (bOn := False) (cOn := False) hns
          (fun hf => by rw [hm] at hf; cases hf) (fun _ h => h.elim)
        exact (eq _ _ _ hs).1 trivial
      · rfl
    · cases hm : m.reverse f j
      · exfalso
        -- `a` off, `b` and `c` on: the OR the forward-only mode allows.
        have hs := twoIntoOne_sound (m := m) (aOn := False) (bOn := True) (cOn := True) hns
          (fun _ _ => trivial) (fun hr => by rw [hm] at hr; cases hr)
        exact (eq _ _ _ hs).2 trivial
      · rfl
  · intro ⟨hfw, hrv⟩ Cell Case E hs e₁ e₂ q h₁ h₂ hd hs₁ hk₁ hs₂ hk₂
    subst hs₁ hk₁
    exact C04 hs h₁ h₂ hd hfw hrv (hs₂ ▸ hk₂ ▸ hfw) (hs₂ ▸ hk₂ ▸ hrv) q

/-- C12 for source kind `f` is implied for every geometry exactly when `f → solid` is grounded. -/
theorem C12Kind_implied_iff (m : Mode) (f : Source) :
    (∀ (Cell Case : Type) (E : Electrical Cell Case) (T : Torches Cell),
        E.Soundness m → TorchRule E T → C12Kind f E T) ↔
      m.forward f .solid = true := by
  constructor
  · intro h
    cases hm : m.forward f .solid
    · exfalso
      -- Torch `a` on support `c`; source `b` is on and feeds `c`, which stays off.
      let E : Electrical Tri Unit :=
        { feeds := fun e => e = ⟨.b, .c, f, .solid⟩
          powered := fun _ x => x ≠ .c
          strong := fun _ _ => False
          cut := fun _ _ => False }
      let T : Torches Tri := { torch := fun x => x = .a, support := fun _ => .c }
      have hs : E.Soundness m := by
        intro e q hf _
        subst hf
        refine ⟨fun hf => (by rw [hm] at hf; cases hf), fun _ hp => ?_⟩
        exact absurd rfl hp
      have ht : TorchRule E T := by
        intro t q htorch
        subst htorch
        exact ⟨fun _ h => h rfl, fun _ h => by cases h⟩
      exact h Tri Unit E T hs ht .a ⟨.b, .c, f, .solid⟩ () rfl rfl rfl rfl rfl
        ⟨fun h => (by cases h), fun h => (by cases h)⟩
    · rfl
  · intro hm Cell Case E T hs ht t e q htorch hf hsrc hj hd
    subst hsrc
    exact C12 hs ht htorch hf hj hd hm q

/-! ## The mode table, decided -/

/-- `Mode.formula`: L1 and C12 for every source; L2 and C04 for every eligible kind. -/
theorem formula_table (f : Source) :
    Mode.formula.forward f .solid = true ∧
    ∀ j, j ≠ .solid → Mode.formula.forward f j = true ∧ Mode.formula.reverse f j = true := by
  refine ⟨rfl, fun j hj => ⟨rfl, ?_⟩⟩
  cases j
  · rfl
  · rfl
  · exact absurd rfl hj

/-- `Mode.mergedDust`: L1 and C12 hold; L2 and C04 only for repeater sinks. -/
theorem mergedDust_table (f : Source) :
    Mode.mergedDust.forward f .solid = true ∧
    (Mode.mergedDust.forward f .repeater = true ∧ Mode.mergedDust.reverse f .repeater = true) ∧
    Mode.mergedDust.reverse f .dust = false := by
  cases f <;> exact ⟨rfl, ⟨rfl, rfl⟩, rfl⟩

/-- `Mode.busLabel`: as merged dust, plus L2 and C04 for dust → dust. -/
theorem busLabel_table (f : Source) :
    Mode.busLabel.forward f .solid = true ∧
    (Mode.busLabel.forward f .repeater = true ∧ Mode.busLabel.reverse f .repeater = true) ∧
    (Mode.busLabel.forward .dust .dust = true ∧ Mode.busLabel.reverse .dust .dust = true) ∧
    (f ≠ .dust → Mode.busLabel.reverse f .dust = false) := by
  refine ⟨rfl, ⟨by cases f <;> rfl, by cases f <;> rfl⟩, ⟨rfl, rfl⟩, ?_⟩
  intro hf
  cases f
  · exact absurd rfl hf
  all_goals rfl

/-- `Mode.graphMask`: no solid or dust sink is grounded; only repeater sinks. -/
theorem graphMask_table (f : Source) :
    Mode.graphMask.forward f .solid = false ∧
    Mode.graphMask.forward f .dust = false ∧
    (Mode.graphMask.forward f .repeater = true ∧ Mode.graphMask.reverse f .repeater = true) := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem graphMaskBus_table (f : Source) :
    Mode.graphMaskBus.forward f .solid = false ∧
    (Mode.graphMaskBus.forward f .repeater = true ∧ Mode.graphMaskBus.reverse f .repeater = true) ∧
    (Mode.graphMaskBus.forward .dust .dust = true ∧ Mode.graphMaskBus.reverse .dust .dust = true) ∧
    (f ≠ .dust → Mode.graphMaskBus.forward f .dust = false) := by
  refine ⟨by cases f <;> rfl, ⟨by cases f <;> rfl, by cases f <;> rfl⟩, ⟨rfl, rfl⟩, ?_⟩
  intro hf
  cases f
  · exact absurd rfl hf
  all_goals rfl

/-- In `graph_mask_power` mode the rule implies no L1 for any source kind. -/
theorem graphMask_L1_fails (f : Source) :
    ¬ ∀ (Cell Case : Type) (E : Electrical Cell Case),
        E.Soundness Mode.graphMask → L1Kind f E := by
  rw [L1Kind_implied_iff]
  exact fun h => by cases f <;> cases h

/-- In `graph_mask_power` mode the rule implies no C12 for any source kind. -/
theorem graphMask_C12_fails (f : Source) :
    ¬ ∀ (Cell Case : Type) (E : Electrical Cell Case) (T : Torches Cell),
        E.Soundness Mode.graphMask → TorchRule E T → C12Kind f E T := by
  rw [C12Kind_implied_iff]
  exact fun h => by cases f <;> cases h

/-- In every merged mode (with or without bus labels) L2 for torch → dust is not implied. -/
theorem busLabel_L2_torch_dust_fails :
    ¬ ∀ (Cell Case : Type) (E : Electrical Cell Case),
        E.Soundness Mode.busLabel → L2Kind .torch .dust E := by
  rw [L2Kind_implied_iff _ _ _ (fun h => by cases h) (fun h => by cases h.1)]
  exact fun h => by cases h.2

/-- Under bus labels L2 holds for every dust → dust `EqEdge`, without the symmetric-feed fact. -/
theorem busLabel_L2_dust_dust :
    ∀ (Cell Case : Type) (E : Electrical Cell Case),
      E.Soundness Mode.busLabel → L2Kind .dust .dust E :=
  (L2Kind_implied_iff _ _ _ (fun h => by cases h) (fun h => by cases h.1)).2 ⟨rfl, rfl⟩

/-- In merged mode without bus labels, dust → dust L2 needs the geometric fact of
`L2_dust_symm`; the mode alone does not imply it. -/
theorem mergedDust_L2_dust_dust_needs_geometry :
    ¬ ∀ (Cell Case : Type) (E : Electrical Cell Case),
        E.Soundness Mode.mergedDust → L2Kind .dust .dust E := by
  rw [L2Kind_implied_iff _ _ _ (fun h => by cases h) (fun h => by cases h.1)]
  exact fun h => by cases h.2

/-- C04 for torch → dust fails in merged mode (two torches OR into one dust line). -/
theorem mergedDust_C04_torch_dust_fails :
    ¬ ∀ (Cell Case : Type) (E : Electrical Cell Case),
        E.Soundness Mode.mergedDust → C04Kind .torch .dust E := by
  rw [C04Kind_implied_iff _ _ _ (fun h => by cases h) (fun h => by cases h.1)]
  exact fun h => by cases h.2

end RedstoneFormal
