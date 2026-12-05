import RedstoneFormal.Lemmas
import RedstoneFormal.Order

/-!
# Candidate constraints of `docs/exact_placer_derived_lemmas.md`

Each candidate `L` gets one of three verdicts over the electrical and order
fragment of Φ_m:

* proved: a theorem `Φ_m ⇒ L` with the `Mode` entries and geometric facts it
  needs as explicit hypotheses, and a `_preserving` corollary from
  `preserving_of_implied`;
* refuted: a fragment solution that violates `L` and a `_not_preserving`
  corollary from `not_preserving_of_witness`. A refutation is a solution of the
  fragment named in its statement, not of the whole rsdsl model; it shows the
  fragment does not imply `L` (the full-model check is still open);
* out of scope: recorded in the documentation with the reason.

The fragments are `ElecPhi` (soundness, torch rule, `StrongExplained`) and
`EagerPhi` from `Order.lean`. Solutions include the auxiliary variables
(`Strong`, `Contrib`, `Rank`, `Stage`), as in the Z3 checks of the document.

Already in `Lemmas.lean`: L1, L2, C04 (with `C04_not_preserving_mergedDust`
below), C12. C27 and C28 (Hall bounds on switch and output sites) are not
expressible here: the fragment has no cell positions, `swSite`, `Inputs`,
`Outputs` or cardinalities.
-/

namespace RedstoneFormal

variable {Cell Case : Type}

/-- The electrical fragment of Φ_m that the candidates read. -/
structure ElecPhi (m : Mode) (T : Torches Cell) (E : Electrical Cell Case) : Prop where
  sound : E.Soundness m
  torch : TorchRule E T
  strong : StrongExplained E

namespace Candidates

/-! ## Mode facts -/

theorem formula_forward (f : Source) (j : Sink) : Mode.formula.forward f j = true := rfl
theorem mergedDust_forward (f : Source) (j : Sink) : Mode.mergedDust.forward f j = true := rfl
theorem formula_reverse_wire (f : Source) :
    Mode.formula.reverse f .dust = true ∧ Mode.formula.reverse f .repeater = true := ⟨rfl, rfl⟩
theorem mergedDust_reverse_repeater (f : Source) : Mode.mergedDust.reverse f .repeater = true := rfl
theorem mergedDust_no_reverse_dust (f : Source) : Mode.mergedDust.reverse f .dust = false := rfl

/-- Soundness under more implications implies soundness under fewer. -/
theorem soundness_mono {E : Electrical Cell Case} {m m' : Mode}
    (hf : ∀ f j, m'.forward f j = true → m.forward f j = true)
    (hr : ∀ f j, m'.reverse f j = true → m.reverse f j = true)
    (h : E.Soundness m) : E.Soundness m' := fun e q hfe ho =>
  ⟨fun hm => (h e q hfe ho).1 (hf _ _ hm), fun hm => (h e q hfe ho).2 (hr _ _ hm)⟩

/-- `Mode.mergedDust` grounds a subset of `Mode.formula`'s implications. -/
theorem soundness_mergedDust_of_formula {E : Electrical Cell Case}
    (h : E.Soundness Mode.formula) : E.Soundness Mode.mergedDust :=
  soundness_mono (m := Mode.formula) (m' := Mode.mergedDust) (fun _ _ h => h)
    (fun f j => by cases f <;> cases j <;> decide) h

/-- Under `Labelled`, equal functions are equal per-case power. -/
theorem sig_iff {E : Electrical Cell Case} {Class : Type} {on : Class → Case → Prop}
    {sig : Cell → Class} (hl : Labelled E on sig) (a b : Cell) :
    (∀ q, on (sig a) q ↔ on (sig b) q) ↔ (∀ q, E.powered q a ↔ E.powered q b) := by
  constructor
  · intro h q; rw [hl q a, hl q b]; exact h q
  · intro h q; rw [← hl q a, ← hl q b]; exact h q

/-- Under `Labelled`, complementary functions are complementary per-case power. -/
theorem sig_iff_not {E : Electrical Cell Case} {Class : Type} {on : Class → Case → Prop}
    {sig : Cell → Class} (hl : Labelled E on sig) (a b : Cell) :
    (∀ q, on (sig a) q ↔ ¬ on (sig b) q) ↔ (∀ q, E.powered q a ↔ ¬ E.powered q b) := by
  constructor
  · intro h q; rw [hl q a, hl q b]; exact h q
  · intro h q; rw [← hl q a, ← hl q b]; exact h q

/-- A block→dust feed that is not cut: the dust is on exactly when the block is strong. -/
theorem dust_iff_strong {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m)
    (hfw : m.forward .solid .dust = true) (hrv : m.reverse .solid .dust = true)
    {e : Feed Cell} (hf : E.feeds e) (hsrc : e.source = .solid) (hsk : e.sink = .dust)
    (hcut : ¬ E.cut e.src e.dst) (q : Case) : E.powered q e.dst ↔ E.strong q e.src := by
  have hopen : ¬ E.isOpen e := fun ho => hcut ho.2
  have hdel : E.delivered q e ↔ E.strong q e.src := by
    unfold Electrical.delivered
    simp [hsrc, hsk]
  have h := hs e q hf hopen
  rw [hsrc, hsk] at h
  exact ⟨fun hp => hdel.1 (h.2 hrv hp), fun hp => h.1 hfw (hdel.2 hp)⟩

end Candidates

open Candidates

/-! ## C01 · torch and support carry complementary functions -/

/-- C01: `T(t) ⇒ ∀q, P(q,t) ↔ ¬P(q,support t)`. Holds in every mode. -/
theorem C01 {E : Electrical Cell Case} {T : Torches Cell} (ht : TorchRule E T) {t : Cell}
    (htorch : T.torch t) (q : Case) : E.powered q t ↔ ¬ E.powered q (T.support t) :=
  ht t q htorch

/-- C01 on signal functions: `on(sig t, q) = ¬on(sig(support t), q)`. -/
theorem C01_sig {E : Electrical Cell Case} {T : Torches Cell} {Class : Type}
    {on : Class → Case → Prop} {sig : Cell → Class} (ht : TorchRule E T)
    (hl : Labelled E on sig) {t : Cell} (htorch : T.torch t) :
    ∀ q, on (sig t) q ↔ ¬ on (sig (T.support t)) q :=
  (sig_iff_not hl _ _).2 (C01 ht htorch)

def C01.clause (T : Torches Cell) {Class : Type} (on : Class → Case → Prop) (sig : Cell → Class) :
    Prop :=
  ∀ t, T.torch t → ∀ q, on (sig t) q ↔ ¬ on (sig (T.support t)) q

theorem C01_preserving (m : Mode) (T : Torches Cell) {Class : Type} (on : Class → Case → Prop) :
    (fun x : Electrical Cell Case × (Cell → Class) =>
        (ElecPhi m T x.1 ∧ Labelled x.1 on x.2) ∧ C01.clause T on x.2)
      = (fun x => ElecPhi m T x.1 ∧ Labelled x.1 on x.2) :=
  preserving_of_implied _ _ fun _ h _ ht => C01_sig h.1.torch h.2 ht

/-! ## C02 · torches on one support -/

/-- C02: two torches on the same support carry the same function. -/
theorem C02 {E : Electrical Cell Case} {T : Torches Cell} (ht : TorchRule E T) {t₁ t₂ : Cell}
    (h₁ : T.torch t₁) (h₂ : T.torch t₂) (hs : T.support t₁ = T.support t₂) (q : Case) :
    E.powered q t₁ ↔ E.powered q t₂ := by
  rw [ht t₁ q h₁, ht t₂ q h₂, hs]

theorem C02_sig {E : Electrical Cell Case} {T : Torches Cell} {Class : Type}
    {on : Class → Case → Prop} {sig : Cell → Class} (ht : TorchRule E T)
    (hl : Labelled E on sig) {t₁ t₂ : Cell} (h₁ : T.torch t₁) (h₂ : T.torch t₂)
    (hs : T.support t₁ = T.support t₂) : ∀ q, on (sig t₁) q ↔ on (sig t₂) q :=
  (sig_iff hl _ _).2 (C02 ht h₁ h₂ hs)

def C02.clause (T : Torches Cell) {Class : Type} (on : Class → Case → Prop) (sig : Cell → Class) :
    Prop :=
  ∀ t₁ t₂, T.torch t₁ → T.torch t₂ → T.support t₁ = T.support t₂ →
    ∀ q, on (sig t₁) q ↔ on (sig t₂) q

theorem C02_preserving (m : Mode) (T : Torches Cell) {Class : Type} (on : Class → Case → Prop) :
    (fun x : Electrical Cell Case × (Cell → Class) =>
        (ElecPhi m T x.1 ∧ Labelled x.1 on x.2) ∧ C02.clause T on x.2)
      = (fun x => ElecPhi m T x.1 ∧ Labelled x.1 on x.2) :=
  preserving_of_implied _ _ fun _ h _ _ h₁ h₂ hs => C02_sig h.1.torch h.2 h₁ h₂ hs

/-! ## C03 · two ordinary wires from one source -/

/-- C03: two `EqEdge`s from one cell end in equal functions (needs both implications on both). -/
theorem C03 {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m) {e₁ e₂ : Feed Cell}
    (h₁ : E.EqEdge e₁) (h₂ : E.EqEdge e₂) (hsrc : e₁.src = e₂.src)
    (hfw₁ : m.forward e₁.source e₁.sink = true) (hrv₁ : m.reverse e₁.source e₁.sink = true)
    (hfw₂ : m.forward e₂.source e₂.sink = true) (hrv₂ : m.reverse e₂.source e₂.sink = true)
    (q : Case) : E.powered q e₁.dst ↔ E.powered q e₂.dst := by
  rw [← L2_power hs h₁ hfw₁ hrv₁ q, ← L2_power hs h₂ hfw₂ hrv₂ q, hsrc]

theorem C03_sig {E : Electrical Cell Case} {m : Mode} {Class : Type} {on : Class → Case → Prop}
    {sig : Cell → Class} (hs : E.Soundness m) (hl : Labelled E on sig) {e₁ e₂ : Feed Cell}
    (h₁ : E.EqEdge e₁) (h₂ : E.EqEdge e₂) (hsrc : e₁.src = e₂.src)
    (hfw₁ : m.forward e₁.source e₁.sink = true) (hrv₁ : m.reverse e₁.source e₁.sink = true)
    (hfw₂ : m.forward e₂.source e₂.sink = true) (hrv₂ : m.reverse e₂.source e₂.sink = true) :
    ∀ q, on (sig e₁.dst) q ↔ on (sig e₂.dst) q :=
  (sig_iff hl _ _).2 (C03 hs h₁ h₂ hsrc hfw₁ hrv₁ hfw₂ hrv₂)

def C03.clause (E : Electrical Cell Case) : Prop :=
  ∀ e₁ e₂ q, E.EqEdge e₁ → E.EqEdge e₂ → e₁.src = e₂.src →
    (E.powered q e₁.dst ↔ E.powered q e₂.dst)

/-- Under `Mode.formula` C03 holds for every pair of `EqEdge`s. -/
theorem C03_preserving_formula (T : Torches Cell) :
    (fun E : Electrical Cell Case => ElecPhi Mode.formula T E ∧ C03.clause E)
      = ElecPhi Mode.formula T := by
  apply preserving_of_implied
  intro E h e₁ e₂ q h₁ h₂ hsrc
  rw [← L2_formula h.sound h₁ q, ← L2_formula h.sound h₂ q, hsrc]

/-! ## C04 in merged-dust mode -/

def C04.clause (E : Electrical Cell Case) : Prop :=
  ∀ e₁ e₂ q, E.EqEdge e₁ → E.EqEdge e₂ → e₁.dst = e₂.dst →
    (E.powered q e₁.src ↔ E.powered q e₂.src)

/-! ## C05 · strong power is power -/

/-- C05: `Hq(b) ⇒ P(q,b)`. Needs forward implications into blocks and `StrongExplained`. -/
theorem C05 {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m) (hst : StrongExplained E)
    (hm : ∀ f, m.forward f .solid = true) {q : Case} {b : Cell} (h : E.strong q b) :
    E.powered q b :=
  powered_of_strong hs hst hm h

def C05.clause (E : Electrical Cell Case) : Prop := ∀ q b, E.strong q b → E.powered q b

theorem C05_preserving (m : Mode) (T : Torches Cell) (hm : ∀ f, m.forward f .solid = true) :
    (fun E : Electrical Cell Case => ElecPhi m T E ∧ C05.clause E) = ElecPhi m T :=
  preserving_of_implied _ _ fun _ h _ _ hb => C05 h.sound h.strong hm hb

/-! ## C06 · block→dust gives a weak lower bound on the block -/

/-- C06: `F(b,d,FB,DS) ∧ ¬Cut(b,d) ⇒ ∀q, P(q,d) ⇒ P(q,b)`. Needs the reverse implication into dust. -/
theorem C06 {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m) (hst : StrongExplained E)
    (hm : ∀ f, m.forward f .solid = true) (hrv : m.reverse .solid .dust = true)
    {e : Feed Cell} (hf : E.feeds e) (hsrc : e.source = .solid) (hsk : e.sink = .dust)
    (hcut : ¬ E.cut e.src e.dst) (q : Case) : E.powered q e.dst → E.powered q e.src := by
  intro hp
  have hopen : ¬ E.isOpen e := fun ho => hcut ho.2
  have hr : m.reverse e.source e.sink = true := by rw [hsrc, hsk]; exact hrv
  have hdel := (hs e q hf hopen).2 hr hp
  unfold Electrical.delivered at hdel
  simp only [hsrc, hsk, and_self, ↓reduceIte] at hdel
  exact powered_of_strong hs hst hm hdel

def C06.clause (E : Electrical Cell Case) : Prop :=
  ∀ e q, E.feeds e → e.source = .solid → e.sink = .dust → ¬ E.cut e.src e.dst →
    E.powered q e.dst → E.powered q e.src

theorem C06_preserving (m : Mode) (T : Torches Cell) (hm : ∀ f, m.forward f .solid = true)
    (hrv : m.reverse .solid .dust = true) :
    (fun E : Electrical Cell Case => ElecPhi m T E ∧ C06.clause E) = ElecPhi m T :=
  preserving_of_implied _ _ fun _ h _ q hf hsrc hsk hcut =>
    C06 h.sound h.strong hm hrv hf hsrc hsk hcut q

/-! ## C07 · dust driven by one block -/

/-- C07: two uncut block→dust feeds from one block end in equal functions. -/
theorem C07 {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m)
    (hfw : m.forward .solid .dust = true) (hrv : m.reverse .solid .dust = true)
    {e₁ e₂ : Feed Cell} (hf₁ : E.feeds e₁) (hf₂ : E.feeds e₂)
    (hsrc₁ : e₁.source = .solid) (hsk₁ : e₁.sink = .dust)
    (hsrc₂ : e₂.source = .solid) (hsk₂ : e₂.sink = .dust) (hb : e₁.src = e₂.src)
    (hc₁ : ¬ E.cut e₁.src e₁.dst) (hc₂ : ¬ E.cut e₂.src e₂.dst) (q : Case) :
    E.powered q e₁.dst ↔ E.powered q e₂.dst := by
  rw [dust_iff_strong hs hfw hrv hf₁ hsrc₁ hsk₁ hc₁ q, dust_iff_strong hs hfw hrv hf₂ hsrc₂ hsk₂ hc₂ q,
    hb]

theorem C07_sig {E : Electrical Cell Case} {m : Mode} {Class : Type} {on : Class → Case → Prop}
    {sig : Cell → Class} (hs : E.Soundness m) (hl : Labelled E on sig)
    (hfw : m.forward .solid .dust = true) (hrv : m.reverse .solid .dust = true)
    {e₁ e₂ : Feed Cell} (hf₁ : E.feeds e₁) (hf₂ : E.feeds e₂)
    (hsrc₁ : e₁.source = .solid) (hsk₁ : e₁.sink = .dust)
    (hsrc₂ : e₂.source = .solid) (hsk₂ : e₂.sink = .dust) (hb : e₁.src = e₂.src)
    (hc₁ : ¬ E.cut e₁.src e₁.dst) (hc₂ : ¬ E.cut e₂.src e₂.dst) :
    ∀ q, on (sig e₁.dst) q ↔ on (sig e₂.dst) q :=
  (sig_iff hl _ _).2 (C07 hs hfw hrv hf₁ hf₂ hsrc₁ hsk₁ hsrc₂ hsk₂ hb hc₁ hc₂)

def C07.clause (E : Electrical Cell Case) : Prop :=
  ∀ e₁ e₂ q, E.feeds e₁ → E.feeds e₂ → e₁.source = .solid → e₁.sink = .dust →
    e₂.source = .solid → e₂.sink = .dust → e₁.src = e₂.src →
    ¬ E.cut e₁.src e₁.dst → ¬ E.cut e₂.src e₂.dst → (E.powered q e₁.dst ↔ E.powered q e₂.dst)

theorem C07_preserving (m : Mode) (T : Torches Cell) (hfw : m.forward .solid .dust = true)
    (hrv : m.reverse .solid .dust = true) :
    (fun E : Electrical Cell Case => ElecPhi m T E ∧ C07.clause E) = ElecPhi m T :=
  preserving_of_implied _ _ fun _ h _ _ q hf₁ hf₂ hsrc₁ hsk₁ hsrc₂ hsk₂ hb hc₁ hc₂ =>
    C07 h.sound hfw hrv hf₁ hf₂ hsrc₁ hsk₁ hsrc₂ hsk₂ hb hc₁ hc₂ q

/-! ## C08 · all strong sources off -/

/-- C08: if every strong source of the block is off, uncut dust beside it is off. -/
theorem C08 {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m) (hst : StrongExplained E)
    (hrv : m.reverse .solid .dust = true) {e : Feed Cell} (hf : E.feeds e)
    (hsrc : e.source = .solid) (hsk : e.sink = .dust) (hcut : ¬ E.cut e.src e.dst) {q : Case}
    (hoff : ∀ e', E.feeds e' → e'.dst = e.src → StrongFeed e' → ¬ E.powered q e'.src) :
    ¬ E.powered q e.dst := by
  intro hp
  have hopen : ¬ E.isOpen e := fun ho => hcut ho.2
  have hr : m.reverse e.source e.sink = true := by rw [hsrc, hsk]; exact hrv
  have hdel := (hs e q hf hopen).2 hr hp
  unfold Electrical.delivered at hdel
  simp only [hsrc, hsk, and_self, ↓reduceIte] at hdel
  obtain ⟨e', hf', hd', hsf, hp'⟩ := hst q e.src hdel
  exact hoff e' hf' hd' hsf hp'

def C08.clause (E : Electrical Cell Case) : Prop :=
  ∀ e q, E.feeds e → e.source = .solid → e.sink = .dust → ¬ E.cut e.src e.dst →
    (∀ e', E.feeds e' → e'.dst = e.src → StrongFeed e' → ¬ E.powered q e'.src) →
    ¬ E.powered q e.dst

theorem C08_preserving (m : Mode) (T : Torches Cell) (hrv : m.reverse .solid .dust = true) :
    (fun E : Electrical Cell Case => ElecPhi m T E ∧ C08.clause E) = ElecPhi m T :=
  preserving_of_implied _ _ fun _ h _ _ hf hsrc hsk hcut hoff =>
    C08 h.sound h.strong hrv hf hsrc hsk hcut hoff

/-! ## C09 · a block's power is exactly the OR of its powered feeds -/

/-- C09: `B(b) ∧ ¬Given(b) ⇒ (P(q,b) ⇔ ⋁{F(u,b,f,BS) ∧ P(q,u)})`. -/
theorem C09 {E : Electrical Cell Case} {m : Mode} {cfg : OrderConfig} {K : Kinds Cell}
    {J : Justification Cell} (hs : E.Soundness m) (ho : OrderRules cfg E J)
    (hc : Coverage E K J) (hm : ∀ f, m.forward f .solid = true)
    {b : Cell} (hb : K.solid b) (hg : ¬ J.given b) (q : Case) :
    E.powered q b ↔ ∃ e, E.feeds e ∧ e.dst = b ∧ e.sink = .solid ∧ E.powered q e.src := by
  constructor
  · intro hp
    obtain ⟨e, hJ, hd, hj, hps⟩ := (hc b hg).2 q hp hb
    exact ⟨e, (ho e (hd ▸ hg) hJ).1, hd, hj, hps⟩
  · intro ⟨e, hf, hd, hj, hps⟩
    have := L1_power hs hf hj (hm e.source) q hps
    rw [hd] at this
    exact this

def C09.clause (K : Kinds Cell) (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ b q, K.solid b → ¬ x.2.given b →
    (x.1.powered q b ↔ ∃ e, x.1.feeds e ∧ e.dst = b ∧ e.sink = .solid ∧ x.1.powered q e.src)

theorem C09_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hm : ∀ f, m.forward f .solid = true) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C09.clause K x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ q hb hg => C09 h.sound h.order h.coverage hm hb hg q

/-! ## C10 · a block with one feeding cell -/

/-- C10: a block whose only `SolidSink` feeds come from `u` carries `u`'s function. -/
theorem C10 {E : Electrical Cell Case} {m : Mode} {cfg : OrderConfig} {K : Kinds Cell}
    {J : Justification Cell} (hs : E.Soundness m) (ho : OrderRules cfg E J)
    (hc : Coverage E K J) (hm : ∀ f, m.forward f .solid = true)
    {b u : Cell} {f : Source} (hb : K.solid b) (hg : ¬ J.given b)
    (hf : E.feeds ⟨u, b, f, .solid⟩)
    (hother : ∀ e, E.feeds e → e.dst = b → e.sink = .solid → e.src = u) (q : Case) :
    E.powered q b ↔ E.powered q u := by
  rw [C09 hs ho hc hm hb hg q]
  constructor
  · intro ⟨e, hfe, hd, hj, hps⟩
    rw [← hother e hfe hd hj]
    exact hps
  · intro hp
    exact ⟨⟨u, b, f, .solid⟩, hf, rfl, rfl, hp⟩

theorem C10_sig {E : Electrical Cell Case} {m : Mode} {cfg : OrderConfig} {K : Kinds Cell}
    {J : Justification Cell} {Class : Type} {on : Class → Case → Prop} {sig : Cell → Class}
    (hs : E.Soundness m) (ho : OrderRules cfg E J) (hc : Coverage E K J)
    (hl : Labelled E on sig) (hm : ∀ f, m.forward f .solid = true)
    {b u : Cell} {f : Source} (hb : K.solid b) (hg : ¬ J.given b)
    (hf : E.feeds ⟨u, b, f, .solid⟩)
    (hother : ∀ e, E.feeds e → e.dst = b → e.sink = .solid → e.src = u) :
    ∀ q, on (sig b) q ↔ on (sig u) q :=
  (sig_iff hl _ _).2 (C10 hs ho hc hm hb hg hf hother)

def C10.clause (K : Kinds Cell) (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ b u f q, K.solid b → ¬ x.2.given b → x.1.feeds ⟨u, b, f, .solid⟩ →
    (∀ e, x.1.feeds e → e.dst = b → e.sink = .solid → e.src = u) →
    (x.1.powered q b ↔ x.1.powered q u)

theorem C10_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hm : ∀ f, m.forward f .solid = true) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C10.clause K x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ _ _ q hb hg hf hother =>
    C10 h.sound h.order h.coverage hm hb hg hf hother q

/-! ## C11 · the last witness of a lit block -/

/-- C11: if every other `SolidSink` witness of a lit block is false, `e` is the witness. -/
theorem C11 {E : Electrical Cell Case} {K : Kinds Cell} {J : Justification Cell}
    (hc : Coverage E K J) {b : Cell} (hb : K.solid b) (hg : ¬ J.given b) {q : Case}
    (hp : E.powered q b) {e : Feed Cell}
    (hall : ∀ e', e' ≠ e → e'.dst = b → e'.sink = .solid → ¬ (J.contrib e' ∧ E.powered q e'.src)) :
    J.contrib e ∧ E.powered q e.src := by
  obtain ⟨e', hJ, hd, hj, hps⟩ := (hc b hg).2 q hp hb
  by_cases he : e' = e
  · subst he; exact ⟨hJ, hps⟩
  · exact absurd ⟨hJ, hps⟩ (hall e' he hd hj)

def C11.clause (K : Kinds Cell) (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ b q e, K.solid b → ¬ x.2.given b → x.1.powered q b →
    (∀ e', e' ≠ e → e'.dst = b → e'.sink = .solid → ¬ (x.2.contrib e' ∧ x.1.powered q e'.src)) →
    x.2.contrib e ∧ x.1.powered q e.src

theorem C11_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C11.clause K x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ _ _ hb hg hp hall => C11 h.coverage hb hg hp hall

/-! ## C13 · torch → dust → own support -/

/--
C13: a torch whose ordinary output feeds a cell that feeds the torch's support
is off in every case. Only forward implications are used, so this holds in
merged-dust mode too.
-/
theorem C13 {E : Electrical Cell Case} {T : Torches Cell} {m : Mode} (hs : E.Soundness m)
    (ht : TorchRule E T) {t : Cell} (htorch : T.torch t) {e₁ e₂ : Feed Cell}
    (h₁ : E.EqEdge e₁) (hsrc : e₁.src = t) (hfw₁ : m.forward e₁.source e₁.sink = true)
    (hf₂ : E.feeds e₂) (h₂src : e₂.src = e₁.dst) (h₂sk : e₂.sink = .solid)
    (h₂dst : e₂.dst = T.support t) (hfw₂ : m.forward e₂.source .solid = true) (q : Case) :
    ¬ E.powered q t := by
  intro hpt
  obtain ⟨hf₁, _, hstrong, hcut⟩ := h₁
  have hopen : ¬ E.isOpen e₁ := fun ho => hcut ho.2
  have hd : E.powered q e₁.dst :=
    (hs e₁ q hf₁ hopen).1 hfw₁ ((E.delivered_of_not_strong hstrong q).2 (hsrc ▸ hpt))
  have hsup : E.powered q e₂.dst := L1_power hs hf₂ h₂sk hfw₂ q (h₂src ▸ hd)
  rw [h₂dst] at hsup
  exact (ht t q htorch).1 hpt hsup

/-- With the label rule "토치는 반드시 꺼짐이 아닌 신호" (some case lights the torch) the motif is impossible. -/
theorem C13_forbidden {E : Electrical Cell Case} {T : Torches Cell} {m : Mode}
    (hs : E.Soundness m) (ht : TorchRule E T) {t : Cell} (htorch : T.torch t)
    {e₁ e₂ : Feed Cell} (h₁ : E.EqEdge e₁) (hsrc : e₁.src = t)
    (hfw₁ : m.forward e₁.source e₁.sink = true) (hf₂ : E.feeds e₂) (h₂src : e₂.src = e₁.dst)
    (h₂sk : e₂.sink = .solid) (h₂dst : e₂.dst = T.support t)
    (hfw₂ : m.forward e₂.source .solid = true) (hlit : ∃ q, E.powered q t) : False := by
  obtain ⟨q, hq⟩ := hlit
  exact C13 hs ht htorch h₁ hsrc hfw₁ hf₂ h₂src h₂sk h₂dst hfw₂ q hq

def C13.clause (T : Torches Cell) (E : Electrical Cell Case) : Prop :=
  ∀ t e₁ e₂ q, T.torch t → E.EqEdge e₁ → e₁.src = t → E.feeds e₂ → e₂.src = e₁.dst →
    e₂.sink = .solid → e₂.dst = T.support t → ¬ E.powered q t

theorem C13_preserving (m : Mode) (T : Torches Cell) (hm : ∀ f j, m.forward f j = true) :
    (fun E : Electrical Cell Case => ElecPhi m T E ∧ C13.clause T E) = ElecPhi m T :=
  preserving_of_implied _ _ fun _ h _ _ _ q htorch h₁ hsrc hf₂ h₂src h₂sk h₂dst =>
    C13 h.sound h.torch htorch h₁ hsrc (hm _ _) hf₂ h₂src h₂sk h₂dst (hm _ _) q

/-- The same motif when the first relation may cross a state cut. -/
def C13.cutClause (T : Torches Cell) (E : Electrical Cell Case) : Prop :=
  ∀ t e₁ e₂ q, T.torch t → E.feeds e₁ → e₁.src = t → E.feeds e₂ → e₂.src = e₁.dst →
    e₂.sink = .solid → e₂.dst = T.support t → ¬ E.powered q t

/-! ## C14 · odd inversion rings -/

/-- A chain of negations alternates with the parity of its length. -/
theorem alternate (p : Nat → Prop) (k : Nat) (h : ∀ i, i < k → (p (i + 1) ↔ ¬ p i)) :
    ∀ i, i ≤ k → (p i ↔ (p 0 ↔ i % 2 = 0)) := by
  intro i
  induction i with
  | zero => intro _; exact ⟨fun hp => ⟨fun _ => rfl, fun _ => hp⟩, fun hh => hh.2 rfl⟩
  | succ i ih =>
    intro hi
    have hstep := h i (by omega)
    have ih' := ih (by omega)
    rw [hstep, ih']
    have hpar : (i + 1) % 2 = 0 ↔ ¬ i % 2 = 0 := by omega
    rw [hpar]
    by_cases h0 : p 0 <;> by_cases hi0 : i % 2 = 0 <;> simp [h0, hi0]

/--
C14: an odd ring of torches in which each support's power *equals* the
previous torch's output (in every case) has no case. The links must be
equivalences; OR paths do not give them (`C14_or_links_not_preserving`).
-/
theorem C14 {E : Electrical Cell Case} {T : Torches Cell} (ht : TorchRule E T)
    (t : Nat → Cell) (k : Nat) (hodd : k % 2 = 1) (htorch : ∀ i, i < k → T.torch (t (i + 1)))
    (hlink : ∀ i, i < k → ∀ q, E.powered q (T.support (t (i + 1))) ↔ E.powered q (t i))
    (hclose : t k = t 0) (q : Case) : False := by
  have hstep : ∀ i, i < k → (E.powered q (t (i + 1)) ↔ ¬ E.powered q (t i)) := by
    intro i hi
    rw [ht _ q (htorch i hi), hlink i hi q]
  have h := alternate (fun i => E.powered q (t i)) k hstep k (Nat.le_refl k)
  simp only [hclose] at h
  have hk : ¬ k % 2 = 0 := by omega
  by_cases hp : E.powered q (t 0)
  · exact hk ((h.1 hp).1 hp)
  · exact hp (h.2 ⟨fun hh => absurd hh hp, fun hh => absurd hh hk⟩)

def C14.clause (T : Torches Cell) (E : Electrical Cell Case) : Prop :=
  ∀ (t : Nat → Cell) (k : Nat), k % 2 = 1 → (∀ i, i < k → T.torch (t (i + 1))) →
    (∀ i, i < k → ∀ q, E.powered q (T.support (t (i + 1))) ↔ E.powered q (t i)) →
    t k = t 0 → Case → False

theorem C14_preserving (m : Mode) (T : Torches Cell) :
    (fun E : Electrical Cell Case => ElecPhi m T E ∧ C14.clause T E) = ElecPhi m T :=
  preserving_of_implied _ _ fun _ h t k hodd htorch hlink hclose q =>
    C14 h.torch t k hodd htorch hlink hclose q

/-- The ring with OR links: each torch only feeds the next support. -/
def C14.orClause (T : Torches Cell) (E : Electrical Cell Case) : Prop :=
  ∀ (t : Nat → Cell) (k : Nat), k % 2 = 1 → (∀ i, i < k → T.torch (t (i + 1))) →
    (∀ i, i < k → ∃ f, E.feeds ⟨t i, T.support (t (i + 1)), f, .solid⟩) →
    t k = t 0 → False

/-! ## C17–C22 · rank and stage paths -/

/-- `RankEdge`: a contribution whose rank the model orders (non-repeater sink, target not given). -/
def RankEdge (J : Justification Cell) (e : Feed Cell) : Prop :=
  J.contrib e ∧ ¬ J.given e.dst ∧ e.sink ≠ .repeater

theorem rankEdge_lt {cfg : OrderConfig} {E : Electrical Cell Case} {J : Justification Cell}
    (ho : OrderRules cfg E J) (hr : cfg.RankOn) {e : Feed Cell} (h : RankEdge J e) :
    J.rank e.src < J.rank e.dst :=
  (ho e h.2.1 h.1).2.2.1 h.2.2 hr

/-- C17: two `RankEdge`s cannot form a 2-cycle. Needs `rank_levels > 0` and no merged dust. -/
theorem C17 {cfg : OrderConfig} {E : Electrical Cell Case} {J : Justification Cell}
    (ho : OrderRules cfg E J) (hr : cfg.RankOn) {e₁ e₂ : Feed Cell}
    (h₁ : RankEdge J e₁) (h₂ : RankEdge J e₂) (h12 : e₁.dst = e₂.src) (h21 : e₂.dst = e₁.src) :
    False := by
  have a := rankEdge_lt ho hr h₁
  have b := rankEdge_lt ho hr h₂
  rw [h12] at a; rw [h21] at b
  omega

def C17.clause (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ e₁ e₂, RankEdge x.2 e₁ → RankEdge x.2 e₂ → e₁.dst = e₂.src → e₂.dst = e₁.src → False

theorem C17_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hr : cfg.RankOn) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C17.clause x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ _ h₁ h₂ h12 h21 => C17 h.order hr h₁ h₂ h12 h21

/-- C19: a `RankEdge` starts below the rank bound and ends above zero. -/
theorem C19 {cfg : OrderConfig} {E : Electrical Cell Case} {J : Justification Cell}
    (ho : OrderRules cfg E J) (hr : cfg.RankOn) (hb : Bounded cfg J) {e : Feed Cell}
    (h : RankEdge J e) : J.rank e.src < cfg.rankLevels ∧ 0 < J.rank e.dst := by
  have a := rankEdge_lt ho hr h
  have b := (hb e.dst).1
  omega

def C19.clause (cfg : OrderConfig) (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ e, RankEdge x.2 e → x.2.rank e.src < cfg.rankLevels ∧ 0 < x.2.rank e.dst

theorem C19_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hr : cfg.RankOn) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C19.clause cfg x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ he => C19 h.order hr h.bounded he

/-- Partial sums `δ 0 + … + δ (k-1)`. -/
def psum (δ : Nat → Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => psum δ k + δ k

/-- A chain of difference constraints `s i + δ i ≤ s (i+1)` adds up. -/
theorem chain_le (s δ : Nat → Nat) (k : Nat) (h : ∀ i, i < k → s i + δ i ≤ s (i + 1)) :
    s 0 + psum δ k ≤ s k := by
  induction k with
  | zero => simp [psum]
  | succ k ih =>
    have a := ih (fun i hi => h i (by omega))
    have b := h k (by omega)
    simp only [psum]
    omega

theorem psum_const_one (k : Nat) : psum (fun _ => 1) k = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [psum, ih]

/-- A path of `RankEdge`s: `c i → c (i+1)` for `i < k`. -/
def RankPath (J : Justification Cell) (c : Nat → Cell) (k : Nat) : Prop :=
  ∀ i, i < k → ∃ e, RankEdge J e ∧ e.src = c i ∧ e.dst = c (i + 1)

theorem rankPath_le {cfg : OrderConfig} {E : Electrical Cell Case} {J : Justification Cell}
    (ho : OrderRules cfg E J) (hr : cfg.RankOn) {c : Nat → Cell} {k : Nat}
    (hp : RankPath J c k) : J.rank (c 0) + k ≤ J.rank (c k) := by
  have := chain_le (fun i => J.rank (c i)) (fun _ => 1) k (fun i hi => by
    obtain ⟨e, he, hs, hd⟩ := hp i hi
    have := rankEdge_lt ho hr he
    rw [hs, hd] at this
    show J.rank (c i) + 1 ≤ J.rank (c (i + 1))
    omega)
  rw [psum_const_one] at this
  exact this

/-- C20: a `RankPath` has at most `rank_levels` edges. -/
theorem C20 {cfg : OrderConfig} {E : Electrical Cell Case} {J : Justification Cell}
    (ho : OrderRules cfg E J) (hr : cfg.RankOn) (hb : Bounded cfg J) {c : Nat → Cell} {k : Nat}
    (hp : RankPath J c k) : k ≤ cfg.rankLevels := by
  have a := rankPath_le ho hr hp
  have b := (hb (c k)).1
  omega

def C20.clause (cfg : OrderConfig) (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ c k, RankPath x.2 c k → cfg.rankLevels < k → False

theorem C20_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hr : cfg.RankOn) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C20.clause cfg x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ _ hp hk => by
    have := C20 h.order hr h.bounded hp
    omega

/-- C22: two consecutive `RankEdge`s raise the rank by at least two. -/
theorem C22 {cfg : OrderConfig} {E : Electrical Cell Case} {J : Justification Cell}
    (ho : OrderRules cfg E J) (hr : cfg.RankOn) {e₁ e₂ : Feed Cell}
    (h₁ : RankEdge J e₁) (h₂ : RankEdge J e₂) (h : e₁.dst = e₂.src) :
    J.rank e₁.src + 2 ≤ J.rank e₂.dst := by
  have a := rankEdge_lt ho hr h₁
  have b := rankEdge_lt ho hr h₂
  rw [h] at a
  omega

def C22.clause (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ e₁ e₂, RankEdge x.2 e₁ → RankEdge x.2 e₂ → e₁.dst = e₂.src →
    x.2.rank e₁.src + 2 ≤ x.2.rank e₂.dst

theorem C22_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hr : cfg.RankOn) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C22.clause x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ _ h₁ h₂ he => C22 h.order hr h₁ h₂ he

/--
One stage constraint `Stage[u] + δ ≤ Stage[v]` of the model: a contribution
into a repeater not across a cut (δ = 1), into anything else unless a dust
sink across a cut (δ = 0), or a torch after its support (δ = 1). Targets are
not `given`.
-/
inductive StageStep (E : Electrical Cell Case) (T : Torches Cell) (J : Justification Cell) :
    Cell → Cell → Nat → Prop where
  | repeater {e : Feed Cell} : J.contrib e → ¬ J.given e.dst → e.sink = .repeater →
      ¬ E.cut e.src e.dst → StageStep E T J e.src e.dst 1
  | other {e : Feed Cell} : J.contrib e → ¬ J.given e.dst → e.sink ≠ .repeater →
      ¬ (e.sink = .dust ∧ E.cut e.src e.dst) → StageStep E T J e.src e.dst 0
  | torch {t : Cell} : T.torch t → ¬ J.given t → StageStep E T J (T.support t) t 1

theorem stageStep_le {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (ho : OrderRules cfg E J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {u v : Cell} {δ : Nat} (h : StageStep E T J u v δ) :
    J.stage u + δ ≤ J.stage v := by
  cases h with
  | repeater hJ hg hj hc => have := (ho _ hg hJ).2.1 hj hs hc; omega
  | other hJ hg hj hc => have := (ho _ hg hJ).2.2.2.1 hj hs hc; omega
  | torch htorch hg => have := ht _ htorch hs hg; omega

/-- A path of stage constraints `c i → c (i+1)` with costs `δ i`. -/
def StagePath (E : Electrical Cell Case) (T : Torches Cell) (J : Justification Cell)
    (c : Nat → Cell) (δ : Nat → Nat) (k : Nat) : Prop :=
  ∀ i, i < k → StageStep E T J (c i) (c (i + 1)) (δ i)

theorem stagePath_le {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (ho : OrderRules cfg E J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {c : Nat → Cell} {δ : Nat → Nat} {k : Nat}
    (hp : StagePath E T J c δ k) : J.stage (c 0) + psum δ k ≤ J.stage (c k) :=
  chain_le (fun i => J.stage (c i)) δ k fun i hi => stageStep_le ho ht hs (hp i hi)

/-- C18: a stage cycle with a strict step is impossible. -/
theorem C18 {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (ho : OrderRules cfg E J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {c : Nat → Cell} {δ : Nat → Nat} {k : Nat}
    (hp : StagePath E T J c δ k) (hcyc : c k = c 0) (hstrict : 0 < psum δ k) : False := by
  have := stagePath_le ho ht hs hp
  rw [hcyc] at this
  omega

def C18.clause (T : Torches Cell) (x : Electrical Cell Case × Justification Cell) : Prop :=
  ∀ c δ k, StagePath x.1 T x.2 c δ k → c k = c 0 → 0 < psum δ k → False

theorem C18_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hs : cfg.StageOn) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C18.clause T x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ _ _ hp hcyc hstrict =>
    C18 h.order h.torchStage hs hp hcyc hstrict

/-- C21: the cost of a stage path is at most `stage_levels`. -/
theorem C21 {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (ho : OrderRules cfg E J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) (hb : Bounded cfg J) {c : Nat → Cell} {δ : Nat → Nat} {k : Nat}
    (hp : StagePath E T J c δ k) : psum δ k ≤ cfg.stageLevels := by
  have a := stagePath_le ho ht hs hp
  have b := (hb (c k)).2
  omega

def C21.clause (cfg : OrderConfig) (T : Torches Cell) (x : Electrical Cell Case × Justification Cell) :
    Prop :=
  ∀ c δ k, StagePath x.1 T x.2 c δ k → cfg.stageLevels < psum δ k → False

theorem C21_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (hs : cfg.StageOn) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧ C21.clause cfg T x)
      = (fun x => EagerPhi m cfg K T x.1 x.2) :=
  preserving_of_implied _ _ fun _ h _ _ _ hp hlong => by
    have := C21 h.order h.torchStage hs h.bounded hp
    omega

/-- C23 (clause form): a stage path of cost `w` from any cell ends at stage at least `w`. -/
theorem C23 {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (ho : OrderRules cfg E J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {c : Nat → Cell} {δ : Nat → Nat} {k : Nat}
    (hp : StagePath E T J c δ k) : psum δ k ≤ J.stage (c k) := by
  have := stagePath_le ho ht hs hp
  omega

/-! ## C24, C26 · timing paths -/

/-- One timing constraint: every present relation, and every torch after its support. -/
inductive TimingStep (E : Electrical Cell Case) (T : Torches Cell) (J : Justification Cell) :
    Cell → Cell → Nat → Prop where
  | feed {e : Feed Cell} : E.feeds e →
      TimingStep E T J e.src e.dst (if e.sink = .repeater then 1 else 0)
  | torch {t : Cell} : T.torch t → TimingStep E T J (T.support t) t 1

theorem timingStep_le {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (htim : TimingRules E T J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {u v : Cell} {δ : Nat} (h : TimingStep E T J u v δ) :
    J.stage u + δ ≤ J.stage v := by
  have key : ∀ t, T.torch t → J.stage (T.support t) < J.stage t := fun t htorch => by
    by_cases hg : J.given t
    · exact htim.2 t htorch hg
    · exact ht t htorch hs hg
  cases h with
  | feed hf => exact htim.1 _ hf
  | torch htorch => have := key _ htorch; omega

def TimingPath (E : Electrical Cell Case) (T : Torches Cell) (J : Justification Cell)
    (c : Nat → Cell) (δ : Nat → Nat) (k : Nat) : Prop :=
  ∀ i, i < k → TimingStep E T J (c i) (c (i + 1)) (δ i)

theorem timingPath_le {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (htim : TimingRules E T J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {c : Nat → Cell} {δ : Nat → Nat} {k : Nat}
    (hp : TimingPath E T J c δ k) : J.stage (c 0) + psum δ k ≤ J.stage (c k) :=
  chain_le (fun i => J.stage (c i)) δ k fun i hi => timingStep_le htim ht hs (hp i hi)

/-- C24: with `timing`, a path of cost `w` into an observed cell with deadline `d` starts by `d - w`. -/
theorem C24 {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (htim : TimingRules E T J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {c : Nat → Cell} {δ : Nat → Nat} {k d : Nat}
    (hp : TimingPath E T J c δ k) (hobs : J.stage (c k) ≤ d) :
    J.stage (c 0) + psum δ k ≤ d := by
  have := timingPath_le htim ht hs hp
  omega

/-- C26: with `timing`, a cycle of relations and torch steps with positive cost is impossible. -/
theorem C26 {cfg : OrderConfig} {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (htim : TimingRules E T J) (ht : TorchStage cfg T J)
    (hs : cfg.StageOn) {c : Nat → Cell} {δ : Nat → Nat} {k : Nat}
    (hp : TimingPath E T J c δ k) (hcyc : c k = c 0) (hstrict : 0 < psum δ k) : False := by
  have := timingPath_le htim ht hs hp
  rw [hcyc] at this
  omega

/-! ## C32 · a switch on a torch's support -/

/-- C32: a switch with input `k` attached to a torch's support: never `on(k,q)` with the torch lit. -/
theorem C32 {E : Electrical Cell Case} {T : Torches Cell} {m : Mode} {Class : Type}
    {on : Class → Case → Prop} (hs : E.Soundness m) (ht : TorchRule E T)
    (hm : m.forward .switch .solid = true) {t u : Cell} {k : Class} (htorch : T.torch t)
    (hf : E.feeds ⟨u, T.support t, .switch, .solid⟩) (hk : ∀ q, E.powered q u ↔ on k q)
    (q : Case) : ¬ (on k q ∧ E.powered q t) := by
  intro ⟨hon, hpt⟩
  exact C12 hs ht htorch hf rfl rfl hm q ⟨hpt, (hk q).2 hon⟩

def C32.clause (T : Torches Cell) {Class : Type} (on : Class → Case → Prop)
    (x : Electrical Cell Case × (Cell → Class)) : Prop :=
  ∀ t u k q, T.torch t → x.1.feeds ⟨u, T.support t, .switch, .solid⟩ → x.2 u = k →
    ¬ (on k q ∧ x.1.powered q t)

theorem C32_preserving (m : Mode) (T : Torches Cell) {Class : Type} (on : Class → Case → Prop)
    (hm : m.forward .switch .solid = true) :
    (fun x : Electrical Cell Case × (Cell → Class) =>
        (ElecPhi m T x.1 ∧ Labelled x.1 on x.2) ∧ C32.clause T on x)
      = (fun x => ElecPhi m T x.1 ∧ Labelled x.1 on x.2) :=
  preserving_of_implied _ _ fun _ h _ u _ q htorch hf hk =>
    C32 h.1.sound h.1.torch hm htorch hf (fun q => hk ▸ h.2 q u) q

/-! ## Refutations in merged-dust mode (C03, C04, C06, C07, C08) -/

/--
One merged-dust solution that refutes five candidates. Torch `torchOff`
(support lit) and torch `torchOn` (support dark) both feed dust `dustOr`,
which is the OR of them; `torchOff` also feeds dust `dustOff`. Torch
`torchUnder` (off) is the only strong source of `block`; dust `dustLit` beside
the block is lit by `torchOn`, dust `dustDark` beside it is dark.
-/
inductive MCell where
  | torchOff | torchOn | suppOff | suppOn | dustOr | dustOff
  | torchUnder | suppUnder | block | dustLit | dustDark
  deriving DecidableEq

namespace MCell

def lit : MCell → Bool
  | torchOn | suppOff | dustOr | suppUnder | dustLit => true
  | _ => false

def f₁ : Feed MCell := ⟨.torchOff, .dustOr, .torch, .dust⟩
def f₂ : Feed MCell := ⟨.torchOff, .dustOff, .torch, .dust⟩
def f₃ : Feed MCell := ⟨.torchOn, .dustOr, .torch, .dust⟩
def f₄ : Feed MCell := ⟨.torchUnder, .block, .torch, .solid⟩
def f₅ : Feed MCell := ⟨.block, .dustLit, .solid, .dust⟩
def f₆ : Feed MCell := ⟨.block, .dustDark, .solid, .dust⟩
def f₇ : Feed MCell := ⟨.torchOn, .dustLit, .torch, .dust⟩

abbrev E : Electrical MCell Unit where
  feeds e := e = f₁ ∨ e = f₂ ∨ e = f₃ ∨ e = f₄ ∨ e = f₅ ∨ e = f₆ ∨ e = f₇
  powered _ c := lit c = true
  strong _ _ := False
  cut _ _ := False

abbrev T : Torches MCell where
  torch c := c = .torchOff ∨ c = .torchOn ∨ c = .torchUnder
  support
    | .torchOff => .suppOff
    | .torchOn => .suppOn
    | .torchUnder => .suppUnder
    | c => c

theorem phi : ElecPhi Mode.mergedDust T E := by
  refine ⟨?_, ?_, ?_⟩
  · intro e q hf _
    cases q
    rcases hf with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨fun _ hd => by unfold Electrical.delivered at hd; revert hd; decide,
        fun hr => by unfold Electrical.delivered; revert hr; decide⟩
  · intro t q ht
    cases q
    rcases ht with rfl | rfl | rfl <;> decide
  · intro q b hb; exact absurd hb id

theorem eqEdge_f₁ : E.EqEdge f₁ := ⟨Or.inl rfl, by decide, by decide, fun h => h⟩
theorem eqEdge_f₂ : E.EqEdge f₂ := ⟨Or.inr (Or.inl rfl), by decide, by decide, fun h => h⟩
theorem eqEdge_f₃ : E.EqEdge f₃ :=
  ⟨Or.inr (Or.inr (Or.inl rfl)), by decide, by decide, fun h => h⟩

theorem feeds_f₅ : E.feeds f₅ := Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))
theorem feeds_f₆ : E.feeds f₆ := Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))

end MCell

/-- C03 is not preserving in merged-dust mode: `dustOr` and `dustOff` share the source `torchOff`. -/
theorem C03_not_preserving_mergedDust :
    (fun E : Electrical MCell Unit => ElecPhi Mode.mergedDust MCell.T E ∧ C03.clause E)
      ≠ ElecPhi Mode.mergedDust MCell.T := by
  apply not_preserving_of_witness _ _ MCell.E MCell.phi
  intro h
  have := h MCell.f₁ MCell.f₂ () MCell.eqEdge_f₁ MCell.eqEdge_f₂ rfl
  revert this; decide

/-- C04 is not preserving in merged-dust mode: `dustOr` is the OR of two torches. -/
theorem C04_not_preserving_mergedDust :
    (fun E : Electrical MCell Unit => ElecPhi Mode.mergedDust MCell.T E ∧ C04.clause E)
      ≠ ElecPhi Mode.mergedDust MCell.T := by
  apply not_preserving_of_witness _ _ MCell.E MCell.phi
  intro h
  have := h MCell.f₁ MCell.f₃ () MCell.eqEdge_f₁ MCell.eqEdge_f₃ rfl
  revert this; decide

/-- C06 is not preserving in merged-dust mode: `dustLit` is lit while `block` is not. -/
theorem C06_not_preserving_mergedDust :
    (fun E : Electrical MCell Unit => ElecPhi Mode.mergedDust MCell.T E ∧ C06.clause E)
      ≠ ElecPhi Mode.mergedDust MCell.T := by
  apply not_preserving_of_witness _ _ MCell.E MCell.phi
  intro h
  have := h MCell.f₅ () MCell.feeds_f₅ rfl rfl (fun h => h)
  revert this; decide

/-- C07 is not preserving in merged-dust mode: `dustLit` and `dustDark` beside one block differ. -/
theorem C07_not_preserving_mergedDust :
    (fun E : Electrical MCell Unit => ElecPhi Mode.mergedDust MCell.T E ∧ C07.clause E)
      ≠ ElecPhi Mode.mergedDust MCell.T := by
  apply not_preserving_of_witness _ _ MCell.E MCell.phi
  intro h
  have := h MCell.f₅ MCell.f₆ () MCell.feeds_f₅ MCell.feeds_f₆ rfl rfl rfl rfl rfl
    (fun h => h) (fun h => h)
  revert this; decide

/-- C08 is not preserving in merged-dust mode: the block's only strong source is off. -/
theorem C08_not_preserving_mergedDust :
    (fun E : Electrical MCell Unit => ElecPhi Mode.mergedDust MCell.T E ∧ C08.clause E)
      ≠ ElecPhi Mode.mergedDust MCell.T := by
  apply not_preserving_of_witness _ _ MCell.E MCell.phi
  intro h
  apply h MCell.f₅ () MCell.feeds_f₅ rfl rfl (fun h => h) _ (by decide)
  intro e' hf' hd' _
  rcases hf' with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> revert hd' <;> decide

/-! ## C13 across a cut -/

/-- A lit torch feeding dust across a state cut; the dark dust feeds the torch's support. -/
inductive CutCell where
  | torch | dust | support
  deriving DecidableEq

namespace CutCell

abbrev E : Electrical CutCell Unit where
  feeds e := e = ⟨.torch, .dust, .torch, .dust⟩ ∨ e = ⟨.dust, .support, .dust, .solid⟩
  powered _ c := c = .torch
  strong _ _ := False
  cut s t := s = .torch ∧ t = .dust

abbrev T : Torches CutCell where
  torch c := c = .torch
  support _ := .support

theorem phi : ElecPhi Mode.formula T E := by
  refine ⟨?_, ?_, ?_⟩
  · intro e q hf hopen
    cases q
    rcases hf with rfl | rfl
    · exact absurd ⟨by decide, ⟨rfl, rfl⟩⟩ hopen
    · exact ⟨fun _ hd => by unfold Electrical.delivered at hd; revert hd; decide,
        fun hr => by unfold Electrical.delivered; revert hr; decide⟩
  · intro t q ht
    cases q
    subst ht
    decide
  · intro q b hb; exact absurd hb id

end CutCell

/-- Dropping `¬Cut` from C13 is not preserving: a latch's next-state torch may feed its own support. -/
theorem C13_cut_not_preserving :
    (fun E : Electrical CutCell Unit => ElecPhi Mode.formula CutCell.T E ∧ C13.cutClause CutCell.T E)
      ≠ ElecPhi Mode.formula CutCell.T := by
  apply not_preserving_of_witness _ _ CutCell.E CutCell.phi
  intro h
  exact h .torch ⟨.torch, .dust, .torch, .dust⟩ ⟨.dust, .support, .dust, .solid⟩ () rfl
    (Or.inl rfl) rfl (Or.inr rfl) rfl rfl rfl rfl

/-! ## C14 with OR links -/

/--
Three dark torches whose supports are lit by an input switch; each torch also
feeds the next support. The ring has odd length, but the supports are ORs, so
it is consistent in a row where the switch is on.
-/
inductive RingCell where
  | t₀ | t₁ | t₂ | s₀ | s₁ | s₂ | lever
  deriving DecidableEq

namespace RingCell

def ring (i : Nat) : RingCell :=
  match i % 3 with
  | 0 => .t₀
  | 1 => .t₁
  | _ => .t₂

abbrev E : Electrical RingCell Unit where
  feeds e :=
    e = ⟨.t₀, .s₁, .torch, .solid⟩ ∨ e = ⟨.t₁, .s₂, .torch, .solid⟩ ∨
    e = ⟨.t₂, .s₀, .torch, .solid⟩ ∨ (e.src = .lever ∧ e.source = .switch ∧ e.sink = .solid ∧
      (e.dst = .s₀ ∨ e.dst = .s₁ ∨ e.dst = .s₂))
  powered _ c := c = .s₀ ∨ c = .s₁ ∨ c = .s₂ ∨ c = .lever
  strong _ c := c = .s₀ ∨ c = .s₁ ∨ c = .s₂
  cut _ _ := False

abbrev T : Torches RingCell where
  torch c := c = .t₀ ∨ c = .t₁ ∨ c = .t₂
  support
    | .t₀ => .s₀
    | .t₁ => .s₁
    | .t₂ => .s₂
    | c => c

theorem phi : ElecPhi Mode.formula T E := by
  refine ⟨?_, ?_, ?_⟩
  · intro e q hf _
    refine ⟨fun _ _ => ?_, fun hr _ => ?_⟩
    · rcases hf with rfl | rfl | rfl | ⟨_, _, _, hd⟩
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (Or.inl rfl))
      · exact Or.inl rfl
      · show e.dst = .s₀ ∨ e.dst = .s₁ ∨ e.dst = .s₂ ∨ e.dst = .lever
        rcases hd with h | h | h
        · exact Or.inl h
        · exact Or.inr (Or.inl h)
        · exact Or.inr (Or.inr (Or.inl h))
    · rcases hf with rfl | rfl | rfl | ⟨_, _, hsk, _⟩
      · exact absurd hr (by decide)
      · exact absurd hr (by decide)
      · exact absurd hr (by decide)
      · rw [hsk] at hr; simp [Mode.formula] at hr
  · intro t q ht
    cases q
    rcases ht with rfl | rfl | rfl <;> decide
  · intro q b hb
    refine ⟨⟨.lever, b, .switch, .solid⟩, Or.inr (Or.inr (Or.inr ⟨rfl, rfl, rfl, hb⟩)), rfl,
      ⟨rfl, Or.inr (Or.inr rfl)⟩, Or.inr (Or.inr (Or.inr rfl))⟩

theorem ring_torch (i : Nat) : T.torch (ring i) := by
  unfold ring
  have : i % 3 < 3 := Nat.mod_lt _ (by decide)
  match h : i % 3, this with
  | 0, _ => exact Or.inl rfl
  | 1, _ => exact Or.inr (Or.inl rfl)
  | 2, _ => exact Or.inr (Or.inr rfl)

theorem ring_feed (i : Nat) : ∃ f, E.feeds ⟨ring i, T.support (ring (i + 1)), f, .solid⟩ := by
  refine ⟨.torch, ?_⟩
  unfold ring
  have : i % 3 < 3 := Nat.mod_lt _ (by decide)
  have h1 : (i + 1) % 3 = (i % 3 + 1) % 3 := by omega
  rw [h1]
  match i % 3, this with
  | 0, _ => exact Or.inl rfl
  | 1, _ => exact Or.inr (Or.inl rfl)
  | 2, _ => exact Or.inr (Or.inr (Or.inl rfl))

end RingCell

/-- An odd ring whose links are only forward feeds is consistent: OR links are not equivalences. -/
theorem C14_or_links_not_preserving :
    (fun E : Electrical RingCell Unit => ElecPhi Mode.formula RingCell.T E ∧ C14.orClause RingCell.T E)
      ≠ ElecPhi Mode.formula RingCell.T := by
  apply not_preserving_of_witness _ _ RingCell.E RingCell.phi
  intro h
  exact h RingCell.ring 3 rfl (fun i _ => RingCell.ring_torch (i + 1))
    (fun i _ => RingCell.ring_feed i) rfl

/-! ## Control candidates C47 and C48 -/

/-- C47: "a relation joins equal functions", without the cut exception. -/
def C47.clause (E : Electrical Cell Case) : Prop :=
  ∀ e q, E.feeds e → (E.powered q e.src ↔ E.powered q e.dst)

/-- C48: "a block→dust relation joins equal power", reading the block's whole power. -/
def C48.clause (E : Electrical Cell Case) : Prop :=
  ∀ e q, E.feeds e → e.source = .solid → e.sink = .dust → (E.powered q e.src ↔ E.powered q e.dst)

/-- `F=true, cut=true, source=true, target=false`: a state cut between `next` and `stored`. -/
inductive LatchCell where
  | next | stored
  deriving DecidableEq

abbrev LatchCell.E : Electrical LatchCell Unit where
  feeds e := e = ⟨.next, .stored, .dust, .dust⟩
  powered _ c := c = .next
  strong _ _ := False
  cut s t := s = .next ∧ t = .stored

/-- The latch witness: soundness holds because the only relation is open. -/
theorem LatchCell.phi : ElecPhi Mode.formula ⟨fun _ => False, id⟩ LatchCell.E := by
  refine ⟨?_, fun _ _ h => absurd h id, fun _ _ h => absurd h id⟩
  intro e q hf hopen
  subst hf
  exact absurd ⟨by decide, ⟨rfl, rfl⟩⟩ hopen

/--
C47 is not preserving in any mode whose reverse implications are among
`Mode.formula`'s (so `Mode.formula` and `Mode.mergedDust`): the witness needs
only the cut exception.
-/
theorem C47_not_preserving (m : Mode)
    (hr : ∀ f j, m.reverse f j = true → Mode.formula.reverse f j = true) :
    (fun E : Electrical LatchCell Unit => ElecPhi m ⟨fun _ => False, id⟩ E ∧ C47.clause E)
      ≠ ElecPhi m ⟨fun _ => False, id⟩ := by
  have h := LatchCell.phi
  apply not_preserving_of_witness _ _ LatchCell.E
    ⟨soundness_mono (m := Mode.formula) (fun _ _ _ => rfl) hr h.sound, h.torch, h.strong⟩
  intro h
  have := (h ⟨.next, .stored, .dust, .dust⟩ () rfl).1 rfl
  cases this

/--
`F=true, blockPower=true, strong=false, dustPower=false`: a block weakly
powered by dust on top, with a dark switch as its only strong source, beside
dark dust.
-/
inductive WeakCell where
  | lever | top | block | sw | dust
  deriving DecidableEq

abbrev WeakCell.E : Electrical WeakCell Unit where
  feeds e := e = ⟨.lever, .top, .switch, .dust⟩ ∨ e = ⟨.top, .block, .dust, .solid⟩ ∨
    e = ⟨.sw, .block, .switch, .solid⟩ ∨ e = ⟨.block, .dust, .solid, .dust⟩
  powered _ c := c = .lever ∨ c = .top ∨ c = .block
  strong _ _ := False
  cut _ _ := False

theorem WeakCell.phi : ElecPhi Mode.formula ⟨fun _ => False, id⟩ WeakCell.E := by
  refine ⟨?_, fun _ _ h => absurd h id, fun _ _ h => absurd h id⟩
  intro e q hf _
  rcases hf with rfl | rfl | rfl | rfl
  · exact ⟨fun _ _ => Or.inr (Or.inl rfl), fun _ _ => Or.inl rfl⟩
  · exact ⟨fun _ _ => Or.inr (Or.inr rfl), fun hr => absurd hr (by decide)⟩
  · refine ⟨fun _ hd => ?_, fun hr => absurd hr (by decide)⟩
    rcases hd with h | h | h <;> cases h
  · refine ⟨fun _ hd => absurd hd id, fun _ hd => ?_⟩
    rcases hd with h | h | h <;> cases h

/-- C48 is not preserving in any mode whose reverse implications are among `Mode.formula`'s. -/
theorem C48_not_preserving (m : Mode)
    (hr : ∀ f j, m.reverse f j = true → Mode.formula.reverse f j = true) :
    (fun E : Electrical WeakCell Unit => ElecPhi m ⟨fun _ => False, id⟩ E ∧ C48.clause E)
      ≠ ElecPhi m ⟨fun _ => False, id⟩ := by
  have h := WeakCell.phi
  apply not_preserving_of_witness _ _ WeakCell.E
    ⟨soundness_mono (m := Mode.formula) (fun _ _ _ => rfl) hr h.sound, h.torch, h.strong⟩
  intro h
  have := (h ⟨.block, .dust, .solid, .dust⟩ () (Or.inr (Or.inr (Or.inr rfl))) rfl rfl).1
    (Or.inr (Or.inr rfl))
  rcases this with h | h | h <;> cases h

/-- `Mode.mergedDust` meets the side condition of `C47_not_preserving` and `C48_not_preserving`. -/
theorem mergedDust_reverse_le_formula :
    ∀ f j, Mode.mergedDust.reverse f j = true → Mode.formula.reverse f j = true := by
  intro f j; cases f <;> cases j <;> decide

end RedstoneFormal
