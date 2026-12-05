import RedstoneFormal.Preservation

/-!
# Region cuts (loop formulas) of lazy acyclicity

`src/transform/place_and_route/local_placer/exact/acyclic.rs` (`region_cut`)
adds, for a set `S` of cells and one truth row, the clause

  (∃ c ∈ S, powered c) →
      (∃ c ∈ S, a torch or switch occupies c ∧ powered c)
    ∨ (∃ e into S, e is an active state cut)
    ∨ (∃ e into S from outside S, e is active ∧ powered (src e)).

`docs/whole_decoder_exact.md` ("가지치기에서 발견한 오류") records that an
earlier version kept only the last disjunct, and so excluded a valid
inverter once a dust cell of a learned region became a torch.

This file proves:

* `regionCut_of_founded`: the current clause holds for *every* set `S` in
  every founded power assignment, so it removes no founded solution
  (`regionCut_preserving`). This covers the translated copies that
  `learn_region` adds, since `S` is arbitrary.
* `founded_of_measure`: an eager rank/stage order with coverage (the
  rank-based model) yields a founded assignment, so every eager solution
  satisfies every region cut.
* `oldRegionCut_not_preserving`: the earlier clause removes a founded
  solution — a single lit torch.

"Founded" is the intended semantics, not all of Minecraft: a ring of
repeaters can stay lit with no driver. The model excludes such rings on
purpose (sequential state is represented only by explicit state cuts), so
completeness here is relative to founded layouts.
-/

namespace RedstoneFormal

/--
The lazy power graph of one candidate layout (`acyclic::power_edges`).
`active e` means every literal of the relation holds (`edge.literals(enc)`),
including the strong driver of a block→dust edge, whose `src` is the driver.
-/
structure PowerGraph (Cell Edge : Type) where
  src : Edge → Cell
  dst : Edge → Cell
  active : Edge → Prop
  /-- A torch or switch occupies the cell (`LazyIndex::drivers`). -/
  driver : Cell → Prop
  /-- The relation is an active state cut (`AuxVars::state_sources`). -/
  stateSource : Edge → Prop

variable {Cell Edge : Type}

/--
A cell is supported in one truth row when power reaches it from a lit driver
or a state cut along active relations whose sources are lit.
-/
inductive Supported (G : PowerGraph Cell Edge) (powered : Cell → Prop) : Cell → Prop where
  | driver {c : Cell} : G.driver c → powered c → Supported G powered c
  | state {e : Edge} : G.stateSource e → Supported G powered (G.dst e)
  | step {e : Edge} : G.active e → powered (G.src e) →
      Supported G powered (G.src e) → Supported G powered (G.dst e)

/-- Every lit cell is supported: no group of cells keeps itself lit. -/
def Founded (G : PowerGraph Cell Edge) (powered : Cell → Prop) : Prop :=
  ∀ c, powered c → Supported G powered c

/-- The clause `region_cut` adds for the set `S` in one truth row. -/
def RegionCut (G : PowerGraph Cell Edge) (powered : Cell → Prop) (S : Cell → Prop) : Prop :=
  (∃ c, S c ∧ powered c) →
    (∃ c, S c ∧ G.driver c ∧ powered c) ∨
    (∃ e, S (G.dst e) ∧ G.stateSource e) ∨
    (∃ e, S (G.dst e) ∧ ¬ S (G.src e) ∧ G.active e ∧ powered (G.src e))

/-- The earlier clause: only an incoming lit relation from outside counts. -/
def OldRegionCut (G : PowerGraph Cell Edge) (powered : Cell → Prop) (S : Cell → Prop) : Prop :=
  (∃ c, S c ∧ powered c) →
    ∃ e, S (G.dst e) ∧ ¬ S (G.src e) ∧ G.active e ∧ powered (G.src e)

/-- The region cut holds for every set of cells in a founded assignment. -/
theorem regionCut_of_founded {G : PowerGraph Cell Edge} {powered : Cell → Prop}
    (hf : Founded G powered) (S : Cell → Prop) : RegionCut G powered S := by
  intro ⟨c, hS, hp⟩
  have hsup := hf c hp
  clear hp
  revert hS
  induction hsup with
  | driver hd hp => exact fun hS => Or.inl ⟨_, hS, hd, hp⟩
  | state hs => exact fun hS => Or.inr (Or.inl ⟨_, hS, hs⟩)
  | @step e ha hp _ ih =>
    intro hS
    by_cases hin : S (G.src e)
    · exact ih hin
    · exact Or.inr (Or.inr ⟨e, hS, hin, ha, hp⟩)

/-- Adding every region cut, for every row and set, keeps every founded solution. -/
theorem regionCut_preserving {Case : Type} (G : PowerGraph Cell Edge) :
    (fun powered : Case → Cell → Prop =>
        (∀ q, Founded G (powered q)) ∧ ∀ q S, RegionCut G (powered q) S)
      = (fun powered => ∀ q, Founded G (powered q)) := by
  apply preserving_of_implied
  intro powered hf q S
  exact regionCut_of_founded (hf q) S

/--
Eager ordering implies foundedness. If every lit cell is a lit driver, the
sink of a state cut, or the sink of an active relation from a lit cell of
smaller measure (the rank/stage order with coverage), the assignment is
founded. Instantiating `μ` with the model's `(Stage, Rank)` order is a
separate obligation listed in the design document.
-/
theorem founded_of_measure {G : PowerGraph Cell Edge} {powered : Cell → Prop}
    (μ : Cell → Nat)
    (h : ∀ c, powered c →
      (G.driver c) ∨ (∃ e, G.dst e = c ∧ G.stateSource e) ∨
      (∃ e, G.dst e = c ∧ G.active e ∧ powered (G.src e) ∧ μ (G.src e) < μ c)) :
    Founded G powered := by
  suffices hn : ∀ n c, μ c = n → powered c → Supported G powered c from
    fun c hp => hn _ c rfl hp
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro c hμ hp
    rcases h c hp with hd | ⟨e, hdst, hs⟩ | ⟨e, hdst, ha, hps, hlt⟩
    · exact Supported.driver hd hp
    · exact hdst ▸ Supported.state hs
    · have hsrc : Supported G powered (G.src e) :=
        ih (μ (G.src e)) (hμ ▸ hlt) (G.src e) rfl hps
      exact hdst ▸ Supported.step ha hps hsrc

/-! ## The earlier clause excluded a valid inverter -/

/-- One lit torch on an unlit support, which the power graph does not contain. -/
def inverterGraph : PowerGraph Unit Empty where
  src e := nomatch e
  dst e := nomatch e
  active _ := False
  driver _ := True
  stateSource _ := False

theorem inverter_founded : Founded inverterGraph (fun _ => True) :=
  fun _ _ => Supported.driver trivial trivial

theorem inverter_violates_old : ¬ OldRegionCut inverterGraph (fun _ => True) (fun _ => True) := by
  intro h
  obtain ⟨e, _⟩ := h ⟨(), trivial, trivial⟩
  exact nomatch e

/-- The earlier clause is not solution preserving. -/
theorem oldRegionCut_not_preserving :
    (fun powered : Unit → Prop =>
        Founded inverterGraph powered ∧ ∀ S, OldRegionCut inverterGraph powered S)
      ≠ (fun powered => Founded inverterGraph powered) := by
  apply not_preserving_of_witness _ _ (fun _ => True) inverter_founded
  intro h
  exact inverter_violates_old (h _)

end RedstoneFormal
