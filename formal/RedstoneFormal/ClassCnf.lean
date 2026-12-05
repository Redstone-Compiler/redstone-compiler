import RedstoneFormal.Domain.Dominance
import RedstoneFormal.ClassNetwork

/-!
# The class-level CNF layer (`class_cnf.rs`, `docs/fast_optimal_class_cnf.md`)

Track N3 puts the class network of `class_bound.rs` into the placement CNF.
The layer adds fresh variables (node literals, network edges, ranks, a cost
totalizer) and clauses over them and the cell variables. This file proves
the parts of "the layer removes no placement" that do not depend on the
physics, and isolates the one hypothesis that does.

* `implied_optPreserving`, `implied_budget`: if every solution of `S`
  extends to the new variables (`Implied S L`), the layer is
  optimality-preserving in the sense of `Domain.OptPreserving`, and every
  budget is feasible with the layer iff it is without. (In fact it keeps
  every solution, not only an optimal one.)
* `nodeLink_canonical`, `nodeLink_iff`: the node literals with the two link
  clause families ("a cell realizing `x` implies `N x`", "`N x` implies some
  cell realizes `x`") have exactly one value: `N x ↔ ∃ c ∈ cells, realizes c x`.
  So the link never constrains the cell variables by itself.
* `levers_add_nodes_le_cells`: levers and present nodes need distinct cells
  (each cell realizes at most one node, levers none), so
  `levers + nodes ≤ blocks`.
* `cost_link_sound`: from that count, the clause "network cost beyond the
  levers ≥ `j + 1` implies blocks ≥ `n + j + 1`" holds in every solution
  whose network cost is at most its node-and-capacity count.

What is *not* proved here: that the network clauses (`class_bound::encode_network`)
are satisfied by the projection of every Φ solution. That is the hypothesis
`Implied` for the network part, argued in `docs/fast_optimal_xor.md` 4.2
with its local facts in `ClassNetwork.lean`.
-/

namespace RedstoneFormal
namespace ClassCnf

open Domain

section Abstract

variable {Asg Aux : Type}

/-- Every solution of `S` extends to the layer's variables. -/
def Implied (S : Asg → Prop) (L : Asg → Aux → Prop) : Prop :=
  ∀ σ, S σ → ∃ τ, L σ τ

/-- An implied layer keeps every solution, so it is optimality-preserving. -/
theorem implied_optPreserving {S : Asg → Prop} {L : Asg → Aux → Prop} {cost : Asg → Nat}
    (h : Implied S L) : OptPreserving S (fun σ => ∃ τ, L σ τ) cost :=
  fun σ hσ => ⟨σ, hσ, h σ hσ, Nat.le_refl _⟩

/-- A budget is feasible with an implied layer iff it is without. -/
theorem implied_budget {S : Asg → Prop} {L : Asg → Aux → Prop} {cost : Asg → Nat}
    (h : Implied S L) (k : Nat) :
    (∃ σ, S σ ∧ cost σ ≤ k) ↔ (∃ σ, (S σ ∧ ∃ τ, L σ τ) ∧ cost σ ≤ k) :=
  (implied_optPreserving h).budget k

/-- Two implied layers together are implied when the second holds for every
extension of the first (here: independent variables). -/
theorem implied_pair {S : Asg → Prop} {Aux₂ : Type} {L₁ : Asg → Aux → Prop}
    {L₂ : Asg → Aux₂ → Prop} (h₁ : Implied S L₁) (h₂ : Implied S L₂) :
    Implied S (fun σ (τ : Aux × Aux₂) => L₁ σ τ.1 ∧ L₂ σ τ.2) := by
  intro σ hσ
  obtain ⟨a, ha⟩ := h₁ σ hσ
  obtain ⟨b, hb⟩ := h₂ σ hσ
  exact ⟨(a, b), ha, hb⟩

end Abstract

section Link

variable {Cell Node : Type}

/-- The two link clause families between node literals `N` and the cells:
forward `realizes c x → N x` and backward `N x → ∃ c ∈ cells, realizes c x`. -/
def NodeLink (cells : List Cell) (realizes : Cell → Node → Prop) (N : Node → Prop) : Prop :=
  (∀ c ∈ cells, ∀ x, realizes c x → N x) ∧ (∀ x, N x → ∃ c ∈ cells, realizes c x)

/-- The canonical value of the node literals satisfies the link. -/
theorem nodeLink_canonical (cells : List Cell) (realizes : Cell → Node → Prop) :
    NodeLink cells realizes (fun x => ∃ c ∈ cells, realizes c x) :=
  ⟨fun c hc _ h => ⟨c, hc, h⟩, fun _ h => h⟩

/-- And it is the only value: the link defines the node literals. -/
theorem nodeLink_iff {cells : List Cell} {realizes : Cell → Node → Prop} {N : Node → Prop}
    (h : NodeLink cells realizes N) : ∀ x, N x ↔ ∃ c ∈ cells, realizes c x := by
  intro x
  constructor
  · exact h.2 x
  · rintro ⟨c, hc, hr⟩
    exact h.1 c hc x hr

/-- The link alone is implied for any constraint set on the cells. -/
theorem nodeLink_implied {S : (Cell → Node → Prop) → Prop} (cells : List Cell) :
    Implied S (fun realizes (N : Node → Prop) => NodeLink cells realizes N) :=
  fun realizes _ => ⟨_, nodeLink_canonical cells realizes⟩

end Link

section Count

variable {Cell Node : Type}

theorem nodup_map_inj {α β : Type} (f : α → β) (hf : ∀ a b, f a = f b → a = b) :
    ∀ (xs : List α), xs.Nodup → (xs.map f).Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
    rw [List.nodup_cons] at h
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_inj f hf xs h.2⟩
    intro hm
    obtain ⟨y, hy, hyx⟩ := List.mem_map.1 hm
    exact h.1 (hf _ _ hyx ▸ hy)

theorem nodup_tagged {Cell Node : Type} :
    ∀ (levers : List Cell) (ns : List Node), levers.Nodup → ns.Nodup →
      (levers.map Sum.inl ++ ns.map Sum.inr : List (Sum Cell Node)).Nodup
  | [], ns, _, hn => by
    simp only [List.map_nil, List.nil_append]
    exact nodup_map_inj Sum.inr (fun _ _ h => Sum.inr.inj h) ns hn
  | l :: ls, ns, hl, hn => by
    rw [List.nodup_cons] at hl
    simp only [List.map_cons, List.cons_append]
    rw [List.nodup_cons]
    refine ⟨?_, nodup_tagged ls ns hl.2 hn⟩
    intro hmem
    rw [List.mem_append] at hmem
    rcases hmem with h | h
    · obtain ⟨y, hy, hyl⟩ := List.mem_map.1 h
      exact hl.1 (Sum.inl.inj hyl ▸ hy)
    · obtain ⟨_, _, h'⟩ := List.mem_map.1 h
      cases h'

/-- Levers and present nodes need distinct cells: each cell realizes at
most one node (`tag`), levers none. -/
theorem levers_add_nodes_le_cells [DecidableEq Cell] [DecidableEq Node]
    (cells levers : List Cell) (ns : List Node) (tag : Cell → Option Node)
    (hl : levers.Nodup) (hn : ns.Nodup) (hlc : ∀ l ∈ levers, l ∈ cells ∧ tag l = none)
    (hnc : ∀ x ∈ ns, ∃ c ∈ cells, tag c = some x) :
    levers.length + ns.length ≤ cells.length := by
  let f : Cell → Sum Cell Node := fun c =>
    match tag c with
    | some x => Sum.inr x
    | none => Sum.inl c
  have h := ClassNetwork.nodes_le_cells cells f (levers.map Sum.inl ++ ns.map Sum.inr)
    (nodup_tagged levers ns hl hn) (by
      intro y hy
      rw [List.mem_append] at hy
      rcases hy with h | h
      · obtain ⟨l, hlm, rfl⟩ := List.mem_map.1 h
        obtain ⟨hcell, htag⟩ := hlc l hlm
        refine ⟨l, hcell, ?_⟩
        simp only [f, htag]
      · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 h
        obtain ⟨c, hc, htag⟩ := hnc x hx
        refine ⟨c, hc, ?_⟩
        simp only [f, htag])
  simpa [List.length_append, List.length_map] using h

/-- The cost link clause holds when the network cost is at most the cells
beyond the levers. -/
theorem cost_link_sound {cost n blocks : Nat} (h : n + cost ≤ blocks) (j : Nat)
    (hj : j + 1 ≤ cost) : n + j + 1 ≤ blocks := by
  omega

end Count

end ClassCnf
end RedstoneFormal
