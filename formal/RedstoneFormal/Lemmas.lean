import RedstoneFormal.Phi
import RedstoneFormal.Preservation

/-!
# Derived lemmas of `docs/exact_placer_derived_lemmas.md`

Each lemma is proved for every geometry and every finite (or infinite) set of
truth-table cases, and names the `Mode` entries it needs. Together with
`preserving_of_implied` this shows the clause removes no solution of the
electrical fragment of Φ.

* `L1`: a solid sink's function contains its source's (`a ≼ b`).
* `L2`: an ordinary dust/repeater feed carries the same function on both ends.
  It needs the *reverse* implication, which `Mode.mergedDust` drops for dust
  sinks; `L2_fails_mergedDust` shows the documented L2 is then not preserving.
* `L2_dust_symm`: in merged mode L2 still holds between connected dust,
  because flat and stair dust feeds come in both directions.
* `C04`: two ordinary feeds into the same cell carry equal functions.
* `C12`: a lit torch's support has no lit solid-sink feed.
-/

namespace RedstoneFormal

variable {Cell Case : Type}

namespace Electrical

variable (E : Electrical Cell Case)

/-- A solid sink is never open, whatever the state cut says. -/
theorem not_open_of_solid {e : Feed Cell} (h : e.sink = .solid) : ¬ E.isOpen e :=
  fun ho => ho.1 h

/-- A solid sink reads the sender's power, not its strong power. -/
theorem delivered_of_solid {e : Feed Cell} (h : e.sink = .solid) (q : Case) :
    E.delivered q e ↔ E.powered q e.src := by
  unfold delivered
  have : ¬ (e.source = .solid ∧ e.sink = .dust) := fun hc => by
    rw [h] at hc; cases hc.2
  simp [this]

/-- Away from a block→dust relation the delivered value is the sender's power. -/
theorem delivered_of_not_strong {e : Feed Cell}
    (h : ¬ (e.source = .solid ∧ e.sink = .dust)) (q : Case) :
    E.delivered q e ↔ E.powered q e.src := by
  unfold delivered
  simp [h]

end Electrical

/-! ## L1 -/

/-- L1, per case: power into a solid sink is monotone. -/
theorem L1_power {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m)
    {e : Feed Cell} (hf : E.feeds e) (hj : e.sink = .solid)
    (hm : m.forward e.source .solid = true) (q : Case) :
    E.powered q e.src → E.powered q e.dst := by
  intro hp
  have hm' : m.forward e.source e.sink = true := by rw [hj]; exact hm
  exact (hs e q hf (E.not_open_of_solid hj)).1 hm'
    ((E.delivered_of_solid hj q).2 hp)

/--
L1: `Feeds(u,v,f,SolidSink) ∧ Sig(u)=a ∧ Sig(v)=b ⇒ a ≼ b`, where
`a ≼ b ⇔ ∀q, on(a,q) ⇒ on(b,q)`.
-/
theorem L1 {E : Electrical Cell Case} {m : Mode} {Class : Type}
    {on : Class → Case → Prop} {sig : Cell → Class}
    (hs : E.Soundness m) (hl : Labelled E on sig)
    {e : Feed Cell} (hf : E.feeds e) (hj : e.sink = .solid)
    (hm : m.forward e.source .solid = true) :
    ∀ q : Case, on (sig e.src) q → on (sig e.dst) q := by
  intro q ha
  exact (hl q e.dst).1 (L1_power hs hf hj hm q ((hl q e.src).2 ha))

/-! ## L2 and its mode dependence -/

/-- The feeds L2 talks about: not into a solid, not block→dust, not across a cut. -/
def Electrical.EqEdge (E : Electrical Cell Case) (e : Feed Cell) : Prop :=
  E.feeds e ∧ e.sink ≠ .solid ∧ ¬ (e.source = .solid ∧ e.sink = .dust) ∧ ¬ E.cut e.src e.dst

/-- L2, per case: both implications make the two ends equal. -/
theorem L2_power {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m)
    {e : Feed Cell} (he : E.EqEdge e)
    (hfw : m.forward e.source e.sink = true) (hrv : m.reverse e.source e.sink = true)
    (q : Case) : E.powered q e.src ↔ E.powered q e.dst := by
  obtain ⟨hf, _, hstrong, hcut⟩ := he
  have hopen : ¬ E.isOpen e := fun ho => hcut ho.2
  have hdel := E.delivered_of_not_strong hstrong q
  have h := hs e q hf hopen
  exact ⟨fun hp => h.1 hfw (hdel.2 hp), fun hp => hdel.1 (h.2 hrv hp)⟩

/-- L2: `EqEdge(u,v) ∧ Sig(u)=a ∧ Sig(v)=b ⇒ a ≡ b`. -/
theorem L2 {E : Electrical Cell Case} {m : Mode} {Class : Type}
    {on : Class → Case → Prop} {sig : Cell → Class}
    (hs : E.Soundness m) (hl : Labelled E on sig)
    {e : Feed Cell} (he : E.EqEdge e)
    (hfw : m.forward e.source e.sink = true) (hrv : m.reverse e.source e.sink = true) :
    ∀ q : Case, on (sig e.src) q ↔ on (sig e.dst) q := by
  intro q
  rw [← hl q e.src, ← hl q e.dst]
  exact L2_power hs he hfw hrv q

/-- Under `Mode.formula` (the documented model) L2 holds for every `EqEdge`. -/
theorem L2_formula {E : Electrical Cell Case} (hs : E.Soundness Mode.formula)
    {e : Feed Cell} (he : E.EqEdge e) (q : Case) :
    E.powered q e.src ↔ E.powered q e.dst := by
  apply L2_power hs he rfl
  have hj := he.2.1
  show (e.sink != Sink.solid) = true
  cases h : e.sink with
  | dust => rfl
  | repeater => rfl
  | solid => exact absurd h hj

/--
In merged-dust mode L2 survives between connected dust: the rsdsl rule
"가루 ↔ 옆 가루 / 계단 가루" adds `Feeds(c, n, FromDust, DustSink)` together with
`Feeds(n, c, FromDust, DustSink)`, so the forward implications of both feeds
give the equivalence. `hsym` is that geometric fact, and `hcut` excludes a
state cut in the reverse direction too.
-/
theorem L2_dust_symm {E : Electrical Cell Case} (hs : E.Soundness Mode.mergedDust)
    {u v : Cell} (hf : E.feeds ⟨u, v, .dust, .dust⟩) (hsym : E.feeds ⟨v, u, .dust, .dust⟩)
    (hcut : ¬ E.cut u v) (hcut' : ¬ E.cut v u) (q : Case) :
    E.powered q u ↔ E.powered q v := by
  have fwd : ∀ a b : Cell, E.feeds ⟨a, b, .dust, .dust⟩ → ¬ E.cut a b →
      E.powered q a → E.powered q b := by
    intro a b hab hc hp
    have hopen : ¬ E.isOpen ⟨a, b, .dust, .dust⟩ := fun ho => hc ho.2
    have hdel : E.delivered q ⟨a, b, .dust, .dust⟩ := by
      unfold Electrical.delivered
      simpa using hp
    exact (hs _ q hab hopen).1 rfl hdel
  exact ⟨fwd u v hf hcut, fwd v u hsym hcut'⟩

/--
Counterexample: in merged-dust mode the documented L2 removes a solution.
Two torches feed one dust cell, which is on whenever either torch is (a
physical OR). In the only case `torchOff` is off and `torchOn` is on, so the
dust is on while one of its feeding torches is off. Every soundness
implication that merged mode grounds holds.
-/
inductive MergedCell where
  | torchOff
  | torchOn
  | dust
  deriving DecidableEq

def mergedExample : Electrical MergedCell Unit where
  feeds e := e.sink = .dust ∧ e.source = .torch ∧ e.dst = .dust ∧ e.src ≠ .dust
  powered _ c := c ≠ .torchOff
  strong _ _ := False
  cut _ _ := False

theorem mergedExample_sound : mergedExample.Soundness Mode.mergedDust := by
  intro e q hf _
  obtain ⟨hj, hsrc, hdst, _⟩ := hf
  refine ⟨fun _ _ => ?_, fun hr _ => ?_⟩
  · show e.dst ≠ .torchOff
    rw [hdst]; intro h; cases h
  · simp [Mode.mergedDust, hj] at hr

/-- The feed from the unlit torch into the dust is an `EqEdge`... -/
theorem mergedExample_eqEdge :
    mergedExample.EqEdge ⟨.torchOff, .dust, .torch, .dust⟩ := by
  unfold Electrical.EqEdge
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact ⟨rfl, rfl, rfl, fun h => by cases h⟩
  · intro h; cases h
  · intro h; cases h.1
  · intro h; exact h

/-- ...but its two ends differ, so the documented L2 is false here. -/
theorem L2_fails_mergedDust :
    ¬ (mergedExample.powered () .torchOff ↔ mergedExample.powered () .dust) := by
  intro h
  have hd : mergedExample.powered () .dust := fun hc => by cases hc
  exact (h.2 hd) rfl

/-- Hence adding L2 as a clause in merged-dust mode is not solution preserving. -/
theorem L2_not_preserving_mergedDust :
    (fun E : Electrical MergedCell Unit =>
        E.Soundness Mode.mergedDust ∧
        ∀ e q, E.EqEdge e → (E.powered q e.src ↔ E.powered q e.dst))
      ≠ (fun E => E.Soundness Mode.mergedDust) := by
  apply not_preserving_of_witness _ _ mergedExample mergedExample_sound
  intro hL
  exact L2_fails_mergedDust (hL _ () mergedExample_eqEdge)

/-! ## C04 -/

/-- C04: two `EqEdge`s into one cell carry equal functions (needs both implications). -/
theorem C04 {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m)
    {e₁ e₂ : Feed Cell} (h₁ : E.EqEdge e₁) (h₂ : E.EqEdge e₂) (hd : e₁.dst = e₂.dst)
    (hfw₁ : m.forward e₁.source e₁.sink = true) (hrv₁ : m.reverse e₁.source e₁.sink = true)
    (hfw₂ : m.forward e₂.source e₂.sink = true) (hrv₂ : m.reverse e₂.source e₂.sink = true)
    (q : Case) : E.powered q e₁.src ↔ E.powered q e₂.src := by
  rw [L2_power hs h₁ hfw₁ hrv₁ q, L2_power hs h₂ hfw₂ hrv₂ q, hd]

/-! ## C12 -/

/--
C12: `T(t) ∧ F(u, support(t), f, BS) ⇒ ∀q, ¬(P(q,t) ∧ P(q,u))`.
A lit source into the support powers it, and a powered support turns the
torch off. No cut or strong-power exception applies to a solid sink.
-/
theorem C12 {E : Electrical Cell Case} {T : Torches Cell} {m : Mode}
    (hs : E.Soundness m) (ht : TorchRule E T)
    {t : Cell} (htorch : T.torch t)
    {e : Feed Cell} (hf : E.feeds e) (hj : e.sink = .solid) (hd : e.dst = T.support t)
    (hm : m.forward e.source .solid = true) (q : Case) :
    ¬ (E.powered q t ∧ E.powered q e.src) := by
  intro ⟨hpt, hpu⟩
  have hsup : E.powered q (T.support t) := hd ▸ L1_power hs hf hj hm q hpu
  exact ((ht t q htorch).1 hpt) hsup

/-- C12 as a solution-preserving clause over all solutions of `Soundness ∧ TorchRule`. -/
theorem C12_preserving (T : Torches Cell) (m : Mode)
    (hm : ∀ f, m.forward f .solid = true) :
    (fun E : Electrical Cell Case =>
        (E.Soundness m ∧ TorchRule E T) ∧
        ∀ t e q, T.torch t → E.feeds e → e.sink = .solid → e.dst = T.support t →
          ¬ (E.powered q t ∧ E.powered q e.src))
      = (fun E => E.Soundness m ∧ TorchRule E T) := by
  apply preserving_of_implied
  intro E ⟨hs, ht⟩ t e q htorch hf hj hd
  exact C12 hs ht htorch hf hj hd (hm e.source) q

end RedstoneFormal
