import RedstoneFormal.Phi
import RedstoneFormal.Preservation
import RedstoneFormal.Lemmas
import RedstoneFormal.RegionCut

/-!
# Order and Coverage of Φ, and when they make power founded

This file restates the justification part of
`src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl`:

* rule "정당화: 기여 관계, 순위·단계 순서" (`OrderRules`),
* the stage half of "토치는 받침 블록의 반대, 받침보다 높은 단계" (`TorchStage`),
* rule "켜진 것은 켜진 원천이 있어야 함" without case ranks (`Coverage`),
* the domains `Rank[c] in 0..=rank_levels`, `Stage[c] in 0..=stage_levels` (`Bounded`),
* the timing rules (`TimingRules`), used only by candidates C24 and C26.

It then compares the eager order with the lazy loop clauses of `acyclic.rs`:

* `eager_founded`: with `rank_levels > 0`, `stage_levels > 0` and no merged
  dust, every eager solution is founded in the power graph whose block→dust
  relations start at the block (`relayGraph`, the `LazyIndex` of a sequential
  instance), with `given` cells as extra roots. Hence every region cut of that
  graph holds (`eager_regionCut`).
* `eager_strong_counterexample`: the same is false for the graph that starts a
  block→dust relation at the block's strong driver (`strongGraph`, the
  `LazyIndex` of a combinational instance and `power_certificate.rs`). An eager
  solution may light a dust cell through a block that only weak power reaches,
  while the block's strong driver is fed by that dust.
* `eager_not_founded_without_rank`, `eager_not_founded_without_stage`: with
  `rank_levels = 0` (or merged dust) or `stage_levels = 0` the order no longer
  implies foundedness; the lazy loop clauses are then needed, and
  `founded_iff_regionCut` shows that all region cuts together are exactly
  foundedness.
* `founded_of_certificate`: the two shared orders of `power_certificate.rs`
  (gathered copies for the in-tree, physical copies for the out-tree) give a
  founded assignment of any power graph, in particular of `strongGraph`.

Geometry stays abstract, as in `Phi.lean`: `feeds` is arbitrary and the facts
the rsdsl geometry guarantees enter as named hypotheses (`StrongExplained`,
`KindsCover`).
-/

namespace RedstoneFormal

variable {Cell Case : Type}

/-! ## Configuration and justification variables -/

/-- The parameters that decide which order constraints rsdsl grounds. -/
structure OrderConfig where
  /-- `rank_levels`; zero selects lazy acyclicity. -/
  rankLevels : Nat
  /-- `stage_levels`; zero drops the stage order. -/
  stageLevels : Nat
  /-- `merged_dust()` (`case_rank_levels > 0 or lazy_dust_merge`). -/
  mergedDust : Bool

namespace OrderConfig

/-- `rank_levels > 0 and not merged_dust()`: non-repeater contributions raise the rank. -/
def RankOn (cfg : OrderConfig) : Prop := 0 < cfg.rankLevels ∧ cfg.mergedDust = false

/-- `stage_levels > 0`: the stage order is grounded. -/
def StageOn (cfg : OrderConfig) : Prop := 0 < cfg.stageLevels

end OrderConfig

/-- The justification variables and the facts the order rules read. -/
structure Justification (Cell : Type) where
  /-- `Contrib(s, t, f, to)`: the relation is chosen as a reason for `t`'s power. -/
  contrib : Feed Cell → Prop
  /-- `Rank[c]`. -/
  rank : Cell → Nat
  /-- `Stage[c]` (an arrival time with `timing`). -/
  stage : Cell → Nat
  /-- `given(c)`: a signal taken from an earlier verified layout. -/
  given : Cell → Prop
  /-- `Unpowered[c]`: the cell carries the constant-off class. -/
  unpowered : Cell → Prop

/-- The cell kinds that coverage distinguishes. Torches come from `Torches`. -/
structure Kinds (Cell : Type) where
  /-- `Kind[c] is Solid`. -/
  solid : Cell → Prop
  /-- `Kind[c] is Dust | Repeater(_)`. -/
  wire : Cell → Prop
  /-- `Kind[c] is Switch(_, _)`. -/
  switch : Cell → Prop

/-- A relation that strongly powers a block: torch below, facing repeater, attached switch. -/
def StrongFeed (e : Feed Cell) : Prop :=
  e.sink = .solid ∧ (e.source = .torch ∨ e.source = .repeater ∨ e.source = .switch)

/--
Geometric fact: `Strong[k, b]` is on only when one of its strong sources is on,
and each strong source of `b` has a `SolidSink` feed into `b`. In rsdsl this
follows from the definitions of `Strong` and the torch, repeater and switch
`Feeds` rules, given `Support` (a switch's attached cell is a block).
-/
def StrongExplained (E : Electrical Cell Case) : Prop :=
  ∀ q b, E.strong q b → ∃ e, E.feeds e ∧ e.dst = b ∧ StrongFeed e ∧ E.powered q e.src

/-! ## The rules -/

/--
Rule "정당화: 기여 관계, 순위·단계 순서", for a target that is not `given`:
a contribution is a present relation; a repeater sink raises the stage unless
it crosses a cut; any other sink raises the rank (when ranks are on) and does
not lower the stage unless it is a dust sink across a cut; a non-solid sink's
contributor is not the constant-off class.
-/
def OrderRules (cfg : OrderConfig) (E : Electrical Cell Case) (J : Justification Cell) : Prop :=
  ∀ e : Feed Cell, ¬ J.given e.dst → J.contrib e →
    E.feeds e ∧
    (e.sink = .repeater → cfg.StageOn → ¬ E.cut e.src e.dst → J.stage e.src < J.stage e.dst) ∧
    (e.sink ≠ .repeater → cfg.RankOn → J.rank e.src < J.rank e.dst) ∧
    (e.sink ≠ .repeater → cfg.StageOn → ¬ (e.sink = .dust ∧ E.cut e.src e.dst) →
      J.stage e.src ≤ J.stage e.dst) ∧
    (e.sink ≠ .solid → ¬ J.unpowered e.src)

/-- A torch that is not `given` comes after its support (`Stage[support] < Stage[c]`). -/
def TorchStage (cfg : OrderConfig) (T : Torches Cell) (J : Justification Cell) : Prop :=
  ∀ t, T.torch t → cfg.StageOn → ¬ J.given t → J.stage (T.support t) < J.stage t

/-- The integer domains `0..=rank_levels` and `0..=stage_levels`. -/
def Bounded (cfg : OrderConfig) (J : Justification Cell) : Prop :=
  ∀ c, J.rank c ≤ cfg.rankLevels ∧ J.stage c ≤ cfg.stageLevels

/--
Rule "켜진 것은 켜진 원천이 있어야 함" without case ranks: a wire that is not
constantly off has a contribution, and a powered block has, in that case, a
contribution from a powered source. (With `case_rank_levels > 0` the rule adds
a case rank to the block part; it then implies this form.)
-/
def Coverage (E : Electrical Cell Case) (K : Kinds Cell) (J : Justification Cell) : Prop :=
  ∀ c, ¬ J.given c →
    (K.wire c → ¬ J.unpowered c → ∃ e, J.contrib e ∧ e.dst = c ∧ e.sink ≠ .solid) ∧
    (∀ q, E.powered q c → K.solid c →
      ∃ e, J.contrib e ∧ e.dst = c ∧ e.sink = .solid ∧ E.powered q e.src)

/-- The constant-off class is off in every case (`Unpowered`, `unpowered(u)`). -/
def UnpoweredOff (E : Electrical Cell Case) (J : Justification Cell) : Prop :=
  ∀ c q, J.unpowered c → ¬ E.powered q c

/-- A powered cell is filled (`Air` carries `Empty`, which is never on). -/
def KindsCover (E : Electrical Cell Case) (K : Kinds Cell) (T : Torches Cell) : Prop :=
  ∀ q c, E.powered q c → K.solid c ∨ K.wire c ∨ T.torch c ∨ K.switch c

/-- The eager electrical and order fragment of Φ_m. -/
structure EagerPhi (m : Mode) (cfg : OrderConfig) (K : Kinds Cell) (T : Torches Cell)
    (E : Electrical Cell Case) (J : Justification Cell) : Prop where
  sound : E.Soundness m
  torch : TorchRule E T
  strong : StrongExplained E
  order : OrderRules cfg E J
  torchStage : TorchStage cfg T J
  bounded : Bounded cfg J
  coverage : Coverage E K J
  unpowered : UnpoweredOff E J
  kinds : KindsCover E K T

/--
Rules "타이밍: 모든 전원 관계가 도착 시각 순서를 지킴": every present relation
orders arrival times (a repeater sink by one tick), and a `given` torch comes
after its support. There is no cut exception.
-/
def TimingRules (E : Electrical Cell Case) (T : Torches Cell) (J : Justification Cell) : Prop :=
  (∀ e, E.feeds e → J.stage e.src + (if e.sink = .repeater then 1 else 0) ≤ J.stage e.dst) ∧
  (∀ t, T.torch t → J.given t → J.stage (T.support t) < J.stage t)

/-! ## Strong power is power -/

/-- A strongly powered block is powered (candidate C05). -/
theorem powered_of_strong {E : Electrical Cell Case} {m : Mode} (hs : E.Soundness m)
    (hst : StrongExplained E) (hm : ∀ f, m.forward f .solid = true)
    {q : Case} {b : Cell} (h : E.strong q b) : E.powered q b := by
  obtain ⟨e, hf, hd, ⟨hj, _⟩, hp⟩ := hst q b h
  have := L1_power hs hf hj (hm e.source) q hp
  rw [hd] at this
  exact this

/-! ## Power graphs of one layout -/

/-- Add roots to a power graph (cells justified elsewhere, here `given` cells). -/
def PowerGraph.withRoots {Edge : Type} (G : PowerGraph Cell Edge) (R : Cell → Prop) :
    PowerGraph Cell Edge :=
  { G with driver := fun c => G.driver c ∨ R c }

/-- A founded assignment with extra roots is founded if the roots are supported. -/
theorem founded_withRoots {Edge : Type} {G : PowerGraph Cell Edge} {p : Cell → Prop}
    {R : Cell → Prop} (hf : Founded (G.withRoots R) p)
    (hR : ∀ c, R c → p c → Supported G p c) : Founded G p := by
  intro c hp
  have h := hf c hp
  induction h with
  | driver hd hp' =>
    rcases hd with hd | hr
    · exact Supported.driver hd hp'
    · exact hR _ hr hp'
  | state hs => exact Supported.state hs
  | step ha hp' _ ih => exact Supported.step ha hp' (ih hp')

/--
The power graph whose block→dust relations start at the block: one edge per
relation. This is `LazyIndex` of an instance with state cuts
(`power_edges(.., distinguish_strong = false)`). Drivers are torches and
switches (`LazyIndex::drivers`); a present relation across a cut into a
non-solid is a state source (`AuxVars::state_sources`).
-/
def relayGraph (E : Electrical Cell Case) (K : Kinds Cell) (T : Torches Cell) :
    PowerGraph Cell (Feed Cell) where
  src e := e.src
  dst e := e.dst
  active e := E.feeds e
  driver c := T.torch c ∨ K.switch c
  stateSource e := E.feeds e ∧ E.isOpen e

/-- Edges of the power graph that separates strong power (`acyclic::PowerEdge`). -/
inductive PowerArc (Cell : Type) where
  /-- A relation that is not block→dust, from its source to its sink. -/
  | plain (e : Feed Cell)
  /-- A block→dust relation `relay`, from the source of a strong feed `driver` of the block. -/
  | strong (driver relay : Feed Cell)

/--
The power graph that separates strong power: a block→dust relation becomes one
edge per strong driver of the block, from the driver to the dust, active when
both relations are present. This is `LazyIndex` of an instance without state
cuts and the graph of `power_certificate.rs`
(`power_edges(.., distinguish_strong = true)`).
-/
def strongGraph (E : Electrical Cell Case) (K : Kinds Cell) (T : Torches Cell) :
    PowerGraph Cell (PowerArc Cell) where
  src
    | .plain e => e.src
    | .strong d _ => d.src
  dst
    | .plain e => e.dst
    | .strong _ r => r.dst
  active
    | .plain e => E.feeds e ∧ ¬ (e.source = .solid ∧ e.sink = .dust)
    | .strong d r => E.feeds r ∧ r.source = .solid ∧ r.sink = .dust ∧
        E.feeds d ∧ StrongFeed d ∧ d.dst = r.src
  driver c := T.torch c ∨ K.switch c
  stateSource
    | .plain e => E.feeds e ∧ E.isOpen e
    | .strong _ r => E.feeds r ∧ E.isOpen r

/--
Founded in the strong graph implies founded in the relay graph: a strong edge
`driver → dust` is the relay path `driver → block → dust`, and the block is on
because its strong driver is.
-/
theorem founded_relay_of_strong {E : Electrical Cell Case} {K : Kinds Cell} {T : Torches Cell}
    {m : Mode} (hs : E.Soundness m) (hm : ∀ f, m.forward f .solid = true) {q : Case}
    (hf : Founded (strongGraph E K T) (E.powered q)) :
    Founded (relayGraph E K T) (E.powered q) := by
  intro c hp
  have h := hf c hp
  clear hp
  induction h with
  | driver hd hp' => exact Supported.driver hd hp'
  | @state a hsa =>
    cases a with
    | plain e => exact Supported.state (G := relayGraph E K T) (e := e) hsa
    | strong d r => exact Supported.state (G := relayGraph E K T) (e := r) hsa
  | @step a ha hp' _ ih =>
    cases a with
    | plain e => exact Supported.step (G := relayGraph E K T) (e := e) ha.1 hp' ih
    | strong d r =>
      obtain ⟨hr, _, _, hd, ⟨hj, _⟩, hdr⟩ := ha
      have hb : E.powered q r.src := by
        have := L1_power hs hd hj (hm d.source) q hp'
        rw [hdr] at this
        exact this
      have hsd : Supported (relayGraph E K T) (E.powered q) r.src := by
        have : Supported (relayGraph E K T) (E.powered q) d.dst :=
          Supported.step (G := relayGraph E K T) (e := d) hd hp' ih
        rw [hdr] at this
        exact this
      exact Supported.step (G := relayGraph E K T) (e := r) hr hb hsd

/-! ## Eager order ⇒ founded (relay graph) -/

/-- The lexicographic `(Stage, Rank)` measure as one natural number. -/
def orderMeasure (cfg : OrderConfig) (J : Justification Cell) (c : Cell) : Nat :=
  J.stage c * (cfg.rankLevels + 1) + J.rank c

theorem orderMeasure_lt_of_rank {cfg : OrderConfig} {J : Justification Cell} {s t : Cell}
    (hst : J.stage s ≤ J.stage t) (hr : J.rank s < J.rank t) :
    orderMeasure cfg J s < orderMeasure cfg J t := by
  unfold orderMeasure
  have := Nat.mul_le_mul_right (cfg.rankLevels + 1) hst
  omega

theorem orderMeasure_lt_of_stage {cfg : OrderConfig} {J : Justification Cell} {s t : Cell}
    (hst : J.stage s < J.stage t) (hr : J.rank s ≤ cfg.rankLevels) :
    orderMeasure cfg J s < orderMeasure cfg J t := by
  unfold orderMeasure
  have h1 := Nat.mul_le_mul_right (cfg.rankLevels + 1) (Nat.succ_le_of_lt hst)
  rw [Nat.succ_mul] at h1
  omega

/--
The eager model is founded. Every powered cell is a torch or switch, a `given`
cell (a root: its power was verified earlier), the sink of an active cut, or
the sink of a present relation from a powered cell of smaller `(Stage, Rank)`:

* a powered block has a contribution from a powered source (coverage);
* a powered wire has a contribution; across a cut it is a state source,
  otherwise the reverse implication of soundness powers its source (for a
  block→dust relation, strongly, and strong power is power).

Needs ranks and stages on, the reverse implication into dust and repeaters
(`Mode.formula`; merged dust drops it, but then ranks are off anyway), and the
forward implication into blocks.
-/
theorem eager_founded {m : Mode} {cfg : OrderConfig} {K : Kinds Cell} {T : Torches Cell}
    {E : Electrical Cell Case} {J : Justification Cell} (h : EagerPhi m cfg K T E J)
    (hrank : cfg.RankOn) (hstage : cfg.StageOn)
    (hrv : ∀ f, m.reverse f .dust = true ∧ m.reverse f .repeater = true)
    (hfw : ∀ f, m.forward f .solid = true) (q : Case) :
    Founded ((relayGraph E K T).withRoots J.given) (E.powered q) := by
  apply founded_of_measure (orderMeasure cfg J)
  intro c hp
  by_cases hg : J.given c
  · exact Or.inl (Or.inr hg)
  rcases h.kinds q c hp with hsolid | hwire | htorch | hswitch
  · -- a block: coverage names a powered contributor
    obtain ⟨e, hJ, hd, hj, hps⟩ := (h.coverage c hg).2 q hp hsolid
    have hg' : ¬ J.given e.dst := hd ▸ hg
    obtain ⟨hf, _, hrk, hstg, _⟩ := h.order e hg' hJ
    have hnr : e.sink ≠ .repeater := by rw [hj]; intro h; cases h
    have hlt := orderMeasure_lt_of_rank (cfg := cfg)
      (hstg hnr hstage (fun hc => by rw [hj] at hc; cases hc.1)) (hrk hnr hrank)
    rw [hd] at hlt
    exact Or.inr (Or.inr ⟨e, hd, hf, hps, hlt⟩)
  · -- a wire: a contribution exists; a cut makes it a state source
    have hnu : ¬ J.unpowered c := fun hu => h.unpowered c q hu hp
    obtain ⟨e, hJ, hd, hj⟩ := (h.coverage c hg).1 hwire hnu
    have hg' : ¬ J.given e.dst := hd ▸ hg
    obtain ⟨hf, hrep, hrk, hstg, _⟩ := h.order e hg' hJ
    by_cases hcut : E.cut e.src e.dst
    · exact Or.inr (Or.inl ⟨e, hd, hf, hj, hcut⟩)
    have hopen : ¬ E.isOpen e := fun ho => hcut ho.2
    have hrv' : m.reverse e.source e.sink = true := by
      cases hs : e.sink with
      | dust => exact (hrv e.source).1
      | repeater => exact (hrv e.source).2
      | solid => exact absurd hs hj
    have hdel : E.delivered q e := (h.sound e q hf hopen).2 hrv' (hd ▸ hp)
    have hps : E.powered q e.src := by
      unfold Electrical.delivered at hdel
      split at hdel
      · exact powered_of_strong h.sound h.strong hfw hdel
      · exact hdel
    have hlt : orderMeasure cfg J e.src < orderMeasure cfg J e.dst := by
      cases hs : e.sink with
      | repeater =>
        exact orderMeasure_lt_of_stage (hrep hs hstage hcut) (h.bounded e.src).1
      | dust =>
        have hnr : e.sink ≠ .repeater := by rw [hs]; intro h; cases h
        exact orderMeasure_lt_of_rank (hstg hnr hstage (fun hc => hcut hc.2)) (hrk hnr hrank)
      | solid => exact absurd hs hj
    rw [hd] at hlt
    exact Or.inr (Or.inr ⟨e, hd, hf, hps, hlt⟩)
  · exact Or.inl (Or.inl (Or.inl htorch))
  · exact Or.inl (Or.inl (Or.inr hswitch))

/-- Hence every region cut of the relay graph (with `given` roots) holds in every eager solution. -/
theorem eager_regionCut {m : Mode} {cfg : OrderConfig} {K : Kinds Cell} {T : Torches Cell}
    {E : Electrical Cell Case} {J : Justification Cell} (h : EagerPhi m cfg K T E J)
    (hrank : cfg.RankOn) (hstage : cfg.StageOn)
    (hrv : ∀ f, m.reverse f .dust = true ∧ m.reverse f .repeater = true)
    (hfw : ∀ f, m.forward f .solid = true) (q : Case) (S : Cell → Prop) :
    RegionCut ((relayGraph E K T).withRoots J.given) (E.powered q) S :=
  regionCut_of_founded (eager_founded h hrank hstage hrv hfw q) S

/--
Without `given` roots: if every powered `given` cell is supported in the lazy
graph (its frozen slice contains its sources), eager solutions are founded in
`LazyIndex`'s own relay graph.
-/
theorem eager_founded_of_given {m : Mode} {cfg : OrderConfig} {K : Kinds Cell}
    {T : Torches Cell} {E : Electrical Cell Case} {J : Justification Cell}
    (h : EagerPhi m cfg K T E J) (hrank : cfg.RankOn) (hstage : cfg.StageOn)
    (hrv : ∀ f, m.reverse f .dust = true ∧ m.reverse f .repeater = true)
    (hfw : ∀ f, m.forward f .solid = true) (q : Case)
    (hgiven : ∀ c, J.given c → E.powered q c → Supported (relayGraph E K T) (E.powered q) c) :
    Founded (relayGraph E K T) (E.powered q) :=
  founded_withRoots (eager_founded h hrank hstage hrv hfw q) hgiven

/-- The eager clause set, as a solution-preservation statement for the relay region cuts. -/
theorem eager_regionCut_preserving (m : Mode) (cfg : OrderConfig) (K : Kinds Cell)
    (T : Torches Cell) (hrank : cfg.RankOn) (hstage : cfg.StageOn)
    (hrv : ∀ f, m.reverse f .dust = true ∧ m.reverse f .repeater = true)
    (hfw : ∀ f, m.forward f .solid = true) :
    (fun x : Electrical Cell Case × Justification Cell =>
        EagerPhi m cfg K T x.1 x.2 ∧
        ∀ q S, RegionCut ((relayGraph x.1 K T).withRoots x.2.given) (x.1.powered q) S)
      = (fun x => EagerPhi m cfg K T x.1 x.2) := by
  apply preserving_of_implied
  intro x h q S
  exact eager_regionCut h hrank hstage hrv hfw q S

/-! ## Region cuts characterize foundedness (lazy acyclicity) -/

/--
All region cuts together are exactly foundedness: if every set `S` satisfies
its cut, take `S` to be the powered cells without support. This is what lazy
acyclicity (`rank_levels = stage_levels = 0`) relies on: `refine` accepts a
model only when its reachability search finds no unsupported powered cell.
-/
theorem founded_iff_regionCut {Edge : Type} (G : PowerGraph Cell Edge) (p : Cell → Prop) :
    Founded G p ↔ ∀ S, RegionCut G p S := by
  constructor
  · intro hf S
    exact regionCut_of_founded hf S
  · intro h c hp
    apply Classical.byContradiction
    intro hns
    have hcut := h (fun c => p c ∧ ¬ Supported G p c) ⟨c, ⟨hp, hns⟩, hp⟩
    rcases hcut with ⟨d, ⟨_, hd⟩, hdrv, hpd⟩ | ⟨e, ⟨_, hd⟩, hst⟩ | ⟨e, ⟨_, hd⟩, hout, ha, hps⟩
    · exact hd (Supported.driver hdrv hpd)
    · exact hd (Supported.state hst)
    · have hsup : Supported G p (G.src e) :=
        Classical.byContradiction fun hn => hout ⟨hps, hn⟩
      exact hd (Supported.step ha hps hsup)

/-! ## The power certificate (`power_certificate.rs`) -/

/-- The two copies of a cell: gathered (in-tree) and physical (out-tree). -/
inductive Copy where
  | gathered
  | physical
  deriving DecidableEq

/-- Arcs of the doubled graph of `power_certificate::encode_graph`. -/
inductive CertArc (Cell Edge : Type) where
  /-- `add_arc(c, n + c, 1)`: gathered power is physical power. -/
  | lift (c : Cell)
  /-- `add_arc(s, t, wire)`: gather along an edge. -/
  | gg (e : Edge)
  /-- `add_arc(n + s, t, wire)`: a physical source starts a gathering. -/
  | pg (e : Edge)
  /-- `add_arc(n + s, n + t, wire)`: distribute along an edge. -/
  | pp (e : Edge)

/-- The doubled graph. It has no state sources (the certificate is combinational). -/
def certGraph {Edge : Type} (G : PowerGraph Cell Edge) : PowerGraph (Copy × Cell) (CertArc Cell Edge) where
  src
    | .lift c => (.gathered, c)
    | .gg e => (.gathered, G.src e)
    | .pg e => (.physical, G.src e)
    | .pp e => (.physical, G.src e)
  dst
    | .lift c => (.physical, c)
    | .gg e => (.gathered, G.dst e)
    | .pg e => (.gathered, G.dst e)
    | .pp e => (.physical, G.dst e)
  active
    | .lift _ => True
    | .gg e => G.active e
    | .pg e => G.active e
    | .pp e => G.active e
  driver v := G.driver v.2
  stateSource _ := False

/-- The value of a copy in one row: a fresh gathered literal, or the physical power. -/
def certValue (gathered powered : Cell → Prop) : Copy × Cell → Prop
  | (.gathered, c) => gathered c
  | (.physical, c) => powered c

/--
The certificate clauses of one row: gathered power implies physical power
("모은 전력은 실제로 켜진 행에서만 사용"), and every lit copy is a driver or has
an arc from a lit copy of smaller shared rank ("모으고 나누는 실제 경로로…").
The rank is the same for every row; the statement holds row by row.
-/
def CertClauses {Edge : Type} (G : PowerGraph Cell Edge) (powered gathered : Cell → Prop)
    (rank : Copy × Cell → Nat) : Prop :=
  (∀ c, gathered c → powered c) ∧
  ∀ v, certValue gathered powered v →
    G.driver v.2 ∨
    ∃ a, (certGraph G).dst a = v ∧ rank ((certGraph G).src a) < rank v ∧
      (certGraph G).active a ∧ certValue gathered powered ((certGraph G).src a)

/-- Support in the doubled graph projects to support of the physical cell. -/
theorem supported_of_cert {Edge : Type} {G : PowerGraph Cell Edge} {powered gathered : Cell → Prop}
    (hg : ∀ c, gathered c → powered c) {v : Copy × Cell}
    (h : Supported (certGraph G) (certValue gathered powered) v) : Supported G powered v.2 := by
  induction h with
  | @driver v hd hv =>
    have hp : powered v.2 := by
      obtain ⟨k, c⟩ := v
      cases k with
      | gathered => exact hg c hv
      | physical => exact hv
    exact Supported.driver hd hp
  | state hs => exact absurd hs id
  | @step a ha hv _ ih =>
    cases a with
    | lift c => exact ih
    | gg e => exact Supported.step (G := G) (e := e) ha (hg _ hv) ih
    | pg e => exact Supported.step (G := G) (e := e) ha hv ih
    | pp e => exact Supported.step (G := G) (e := e) ha hv ih

/--
The two shared orders of `power_certificate.rs` give a founded assignment. The
doubled graph is founded by `founded_of_measure` with the certificate rank;
support then projects to the physical graph. Used with `strongGraph`, every
region cut of `LazyIndex` (combinational) holds in a certified solution.
-/
theorem founded_of_certificate {Edge : Type} {G : PowerGraph Cell Edge}
    {powered gathered : Cell → Prop} {rank : Copy × Cell → Nat}
    (h : CertClauses G powered gathered rank) : Founded G powered := by
  have hcert : Founded (certGraph G) (certValue gathered powered) := by
    apply founded_of_measure rank
    intro v hv
    rcases h.2 v hv with hd | ⟨a, hdst, hlt, ha, hvs⟩
    · exact Or.inl hd
    · exact Or.inr (Or.inr ⟨a, hdst, ha, hvs, hdst ▸ hlt⟩)
  intro c hp
  exact supported_of_cert (v := (.physical, c)) h.1 (hcert _ hp)

/-- A certified solution satisfies every region cut of the strong graph. -/
theorem certificate_regionCut {E : Electrical Cell Case} {K : Kinds Cell} {T : Torches Cell}
    {q : Case} {gathered : Cell → Prop} {rank : Copy × Cell → Nat}
    (h : CertClauses (strongGraph E K T) (E.powered q) gathered rank) (S : Cell → Prop) :
    RegionCut (strongGraph E K T) (E.powered q) S :=
  regionCut_of_founded (founded_of_certificate h) S

/-! ## Counterexamples: what the eager order does not give -/

/--
Cells of the strong-graph counterexample: switch `lever`, dust `weak` pointing
into block `block` (weak power), dust `lit` beside the block, repeater `rep`
facing the block and fed from `lit`. In a real layout `lit` reaches `rep`
through a dust line; one relation stands for that line here.
-/
inductive LoopCell where
  | lever | weak | block | lit | rep
  deriving DecidableEq

namespace LoopCell

def fLever : Feed LoopCell := ⟨.lever, .weak, .switch, .dust⟩
def fWeak : Feed LoopCell := ⟨.weak, .block, .dust, .solid⟩
def fRep : Feed LoopCell := ⟨.rep, .block, .repeater, .solid⟩
def fBlock : Feed LoopCell := ⟨.block, .lit, .solid, .dust⟩
def fLit : Feed LoopCell := ⟨.lit, .rep, .dust, .repeater⟩

/-- Everything is on in the one row; the block is strongly powered by the repeater. -/
def E : Electrical LoopCell Unit where
  feeds e := e = fLever ∨ e = fWeak ∨ e = fRep ∨ e = fBlock ∨ e = fLit
  powered _ _ := True
  strong _ b := b = .block
  cut _ _ := False

/-- The block is justified by the weak dust, not by the repeater. -/
def J : Justification LoopCell where
  contrib e := e = fLever ∨ e = fWeak ∨ e = fBlock ∨ e = fLit
  rank
    | .lever => 0 | .weak => 1 | .block => 2 | .lit => 3 | .rep => 0
  stage
    | .rep => 1 | _ => 0
  given _ := False
  unpowered _ := False

def K : Kinds LoopCell where
  solid x := x = .block
  wire x := x = .weak ∨ x = .lit ∨ x = .rep
  switch x := x = .lever

def T : Torches LoopCell where
  torch _ := False
  support x := x

def cfg : OrderConfig := ⟨24, 24, false⟩

theorem cfg_rankOn : cfg.RankOn := ⟨by decide, rfl⟩
theorem cfg_stageOn : cfg.StageOn := show 0 < 24 by decide

theorem eager : EagerPhi Mode.formula cfg K T E J := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro e q hf _
    refine ⟨fun _ _ => trivial, fun _ _ => ?_⟩
    unfold Electrical.delivered
    split
    · rename_i hsd
      rcases hf with rfl | rfl | rfl | rfl | rfl <;>
        first | rfl | (exfalso; revert hsd; decide)
    · trivial
  · intro t _ ht; exact absurd ht id
  · intro q b hb
    exact ⟨fRep, Or.inr (Or.inr (Or.inl rfl)), hb.symm, ⟨rfl, Or.inr (Or.inl rfl)⟩, trivial⟩
  · intro e _ hJ
    have hu : e.sink ≠ .solid → ¬ J.unpowered e.src := fun _ hu => hu
    rcases hJ with rfl | rfl | rfl | rfl
    · exact ⟨Or.inl rfl, fun h => (by cases h), fun _ _ => by decide,
        fun _ _ _ => by decide, hu⟩
    · exact ⟨Or.inr (Or.inl rfl), fun h => (by cases h), fun _ _ => by decide,
        fun _ _ _ => by decide, hu⟩
    · exact ⟨Or.inr (Or.inr (Or.inr (Or.inl rfl))), fun h => (by cases h),
        fun _ _ => by decide, fun _ _ _ => by decide, hu⟩
    · exact ⟨Or.inr (Or.inr (Or.inr (Or.inr rfl))), fun _ _ _ => by decide,
        fun h => absurd rfl h, fun h => absurd rfl h, hu⟩
  · intro t ht; exact absurd ht id
  · intro x; cases x <;> decide
  · intro x _
    refine ⟨fun hw _ => ?_, fun q _ hs => ?_⟩
    · rcases hw with rfl | rfl | rfl
      · exact ⟨fLever, Or.inl rfl, rfl, by decide⟩
      · exact ⟨fBlock, Or.inr (Or.inr (Or.inl rfl)), rfl, by decide⟩
      · exact ⟨fLit, Or.inr (Or.inr (Or.inr rfl)), rfl, by decide⟩
    · have hs : x = .block := hs
      subst hs
      exact ⟨fWeak, Or.inr (Or.inl rfl), rfl, rfl, trivial⟩
  · intro x q hu; exact absurd hu id
  · intro q x _
    cases x
    · exact Or.inr (Or.inr (Or.inr rfl))
    · exact Or.inr (Or.inl (Or.inl rfl))
    · exact Or.inl rfl
    · exact Or.inr (Or.inl (Or.inr (Or.inl rfl)))
    · exact Or.inr (Or.inl (Or.inr (Or.inr rfl)))

/-- The loop `lit → rep ⇒ block → lit` gets no power from outside in the strong graph. -/
theorem strong_cut_fails :
    ¬ RegionCut (strongGraph E K T) (E.powered ()) (fun x => x = .lit ∨ x = .rep) := by
  intro h
  rcases h ⟨.lit, Or.inl rfl, trivial⟩ with
    ⟨x, hx, hdrv, _⟩ | ⟨a, _, hst⟩ | ⟨a, hin, hout, ha, _⟩
  · rcases hdrv with ht | hw
    · exact ht
    · have hw : x = .lever := hw
      subst hw
      rcases hx with h | h <;> cases h
  · cases a with
    | plain e => exact hst.2.2
    | strong _ r => exact hst.2.2
  · cases a with
    | plain e =>
      obtain ⟨hf, hns⟩ := ha
      rcases hf with rfl | rfl | rfl | rfl | rfl
      · rcases hin with h | h <;> cases h
      · rcases hin with h | h <;> cases h
      · rcases hin with h | h <;> cases h
      · exact hns ⟨rfl, rfl⟩
      · exact hout (Or.inl rfl)
    | strong dr r =>
      obtain ⟨_, _, _, hd, ⟨hsk, hk⟩, _⟩ := ha
      rcases hd with rfl | rfl | rfl | rfl | rfl
      · cases hsk
      · rcases hk with h | h | h <;> cases h
      · exact hout (Or.inr rfl)
      · cases hsk
      · cases hsk

end LoopCell

/--
The eager order does not make power founded in the graph that separates
strong power. In `LoopCell` the block is covered by the weak dust, the dust
`lit` contributes from the block with `Rank[block] < Rank[lit]`, and the
repeater that strongly powers the block is fed by `lit`. Every eager rule
holds, yet `{lit, rep}` has no driver and no lit edge from outside. So the
region cuts that `refine` adds for a combinational instance remove this eager
solution. It is unfounded, the only kind of solution they remove
(`regionCut_of_founded`). In the relay graph the edge `block → lit` supports
it, as `eager_founded` requires.
-/
theorem eager_strong_counterexample :
    EagerPhi Mode.formula LoopCell.cfg LoopCell.K LoopCell.T LoopCell.E LoopCell.J ∧
    LoopCell.cfg.RankOn ∧ LoopCell.cfg.StageOn ∧
    ¬ Founded (strongGraph LoopCell.E LoopCell.K LoopCell.T) (LoopCell.E.powered ()) :=
  ⟨LoopCell.eager, LoopCell.cfg_rankOn, LoopCell.cfg_stageOn,
    fun hf => LoopCell.strong_cut_fails (regionCut_of_founded hf _)⟩

/-- So "every eager solution satisfies every strong-graph region cut" is false. -/
theorem eager_strong_regionCut_not_preserving :
    (fun x : Electrical LoopCell Unit × Justification LoopCell =>
        EagerPhi Mode.formula LoopCell.cfg LoopCell.K LoopCell.T x.1 x.2 ∧
        ∀ q S, RegionCut (strongGraph x.1 LoopCell.K LoopCell.T) (x.1.powered q) S)
      ≠ (fun x => EagerPhi Mode.formula LoopCell.cfg LoopCell.K LoopCell.T x.1 x.2) := by
  apply not_preserving_of_witness _ _ (LoopCell.E, LoopCell.J) LoopCell.eager
  intro h
  exact LoopCell.strong_cut_fails (h () _)

/-- Two wire cells `a`, `b` that feed each other and are both on, with no driver. -/
inductive PairCell where
  | a | b
  deriving DecidableEq

namespace PairCell

def K : Kinds PairCell where
  solid _ := False
  wire _ := True
  switch _ := False

def T : Torches PairCell where
  torch _ := False
  support x := x

/-- Dust `a` and dust `b` justify each other. -/
def dustE : Electrical PairCell Unit where
  feeds e := e = ⟨.a, .b, .dust, .dust⟩ ∨ e = ⟨.b, .a, .dust, .dust⟩
  powered _ _ := True
  strong _ _ := False
  cut _ _ := False

def dustJ : Justification PairCell where
  contrib e := e = ⟨.a, .b, .dust, .dust⟩ ∨ e = ⟨.b, .a, .dust, .dust⟩
  rank _ := 0
  stage _ := 0
  given _ := False
  unpowered _ := False

/-- Dust `a` feeds repeater `b`, which feeds `a` back. -/
def repE : Electrical PairCell Unit where
  feeds e := e = ⟨.a, .b, .dust, .repeater⟩ ∨ e = ⟨.b, .a, .repeater, .dust⟩
  powered _ _ := True
  strong _ _ := False
  cut _ _ := False

def repJ : Justification PairCell where
  contrib e := e = ⟨.a, .b, .dust, .repeater⟩ ∨ e = ⟨.b, .a, .repeater, .dust⟩
  rank
    | .a => 1 | .b => 0
  stage _ := 0
  given _ := False
  unpowered _ := False

/-- With no driver, no cut and no `given` cell, the pair is unfounded. -/
theorem not_founded {E : Electrical PairCell Unit} {J : Justification PairCell}
    (hg : ∀ x, ¬ J.given x) (hcut : ∀ s t, ¬ E.cut s t) (hp : E.powered () .a) :
    ¬ Founded ((relayGraph E K T).withRoots J.given) (E.powered ()) := by
  intro hf
  rcases regionCut_of_founded hf (fun _ => True) ⟨.a, trivial, hp⟩ with
    ⟨x, _, hd, _⟩ | ⟨e, _, hst⟩ | ⟨e, _, hout, _⟩
  · rcases hd with (ht | hs) | hgv
    · exact ht
    · exact hs
    · exact hg x hgv
  · exact hcut _ _ hst.2.2
  · exact hout trivial

theorem dust_eager (cfg : OrderConfig) (hr : ¬ cfg.RankOn) :
    EagerPhi Mode.formula cfg K T dustE dustJ := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro e q hf _
    refine ⟨fun _ _ => trivial, fun _ _ => ?_⟩
    unfold Electrical.delivered
    split
    · rename_i hsd
      rcases hf with rfl | rfl <;> exact absurd hsd.1 (by decide)
    · trivial
  · intro t _ ht; exact absurd ht id
  · intro q y hy; exact absurd hy id
  · intro e _ hJ
    rcases hJ with rfl | rfl
    · exact ⟨Or.inl rfl, fun h => (by cases h), fun _ h => absurd h hr,
        fun _ _ _ => Nat.le_refl _, fun _ hu => hu⟩
    · exact ⟨Or.inr rfl, fun h => (by cases h), fun _ h => absurd h hr,
        fun _ _ _ => Nat.le_refl _, fun _ hu => hu⟩
  · intro t ht; exact absurd ht id
  · intro x; exact ⟨Nat.zero_le _, Nat.zero_le _⟩
  · intro x _
    refine ⟨fun _ _ => ?_, fun _ _ hs => absurd hs id⟩
    cases x
    · exact ⟨⟨.b, .a, .dust, .dust⟩, Or.inr rfl, rfl, by decide⟩
    · exact ⟨⟨.a, .b, .dust, .dust⟩, Or.inl rfl, rfl, by decide⟩
  · intro x q hu; exact absurd hu id
  · intro q x _; exact Or.inr (Or.inl trivial)

theorem rep_eager (cfg : OrderConfig) (hr : 0 < cfg.rankLevels) (hs : ¬ cfg.StageOn) :
    EagerPhi Mode.formula cfg K T repE repJ := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro e q hf _
    refine ⟨fun _ _ => trivial, fun _ _ => ?_⟩
    unfold Electrical.delivered
    split
    · rename_i hsd
      rcases hf with rfl | rfl <;> exact absurd hsd.1 (by decide)
    · trivial
  · intro t _ ht; exact absurd ht id
  · intro q y hy; exact absurd hy id
  · intro e _ hJ
    rcases hJ with rfl | rfl
    · exact ⟨Or.inl rfl, fun _ h => absurd h hs, fun h => absurd rfl h,
        fun h => absurd rfl h, fun _ hu => hu⟩
    · exact ⟨Or.inr rfl, fun h => (by cases h), fun _ _ => by decide,
        fun _ h => absurd h hs, fun _ hu => hu⟩
  · intro t ht; exact absurd ht id
  · intro x
    cases x
    · exact ⟨hr, Nat.zero_le _⟩
    · exact ⟨Nat.zero_le _, Nat.zero_le _⟩
  · intro x _
    refine ⟨fun _ _ => ?_, fun _ _ hs => absurd hs id⟩
    cases x
    · exact ⟨⟨.b, .a, .repeater, .dust⟩, Or.inr rfl, rfl, by decide⟩
    · exact ⟨⟨.a, .b, .dust, .repeater⟩, Or.inl rfl, rfl, by decide⟩
  · intro x q hu; exact absurd hu id
  · intro q x _; exact Or.inr (Or.inl trivial)

end PairCell

/--
Without ranks (`rank_levels = 0`, the lazy default, or merged dust, where rsdsl
grounds no `Rank` inequality) two dust cells may justify each other: every
eager rule holds and the pair is unfounded. This holds for every `stage_levels`.
-/
theorem eager_not_founded_without_rank (cfg : OrderConfig) (hr : ¬ cfg.RankOn) :
    EagerPhi Mode.formula cfg PairCell.K PairCell.T PairCell.dustE PairCell.dustJ ∧
    ¬ Founded ((relayGraph PairCell.dustE PairCell.K PairCell.T).withRoots PairCell.dustJ.given)
      (PairCell.dustE.powered ()) :=
  ⟨PairCell.dust_eager cfg hr, PairCell.not_founded (fun _ h => h) (fun _ _ h => h) trivial⟩

/--
Without stages (`stage_levels = 0`) a repeater sink has no order at all, so a
dust cell and a repeater may justify each other even with ranks on.
-/
theorem eager_not_founded_without_stage (cfg : OrderConfig) (hr : 0 < cfg.rankLevels)
    (hs : ¬ cfg.StageOn) :
    EagerPhi Mode.formula cfg PairCell.K PairCell.T PairCell.repE PairCell.repJ ∧
    ¬ Founded ((relayGraph PairCell.repE PairCell.K PairCell.T).withRoots PairCell.repJ.given)
      (PairCell.repE.powered ()) :=
  ⟨PairCell.rep_eager cfg hr hs, PairCell.not_founded (fun _ h => h) (fun _ _ h => h) trivial⟩

end RedstoneFormal
