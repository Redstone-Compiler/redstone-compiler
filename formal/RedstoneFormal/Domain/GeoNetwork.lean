import RedstoneFormal.ClassNetwork

/-!
# The class network as a Lean predicate (track G0, `docs/class_network_projection.md`)

`class_bound.rs::encode_network` builds a CNF whose models are *class networks*:
abstract nodes over truth-table masks, edges between them, a rank order and a
cost. This file states the same constraints as a Lean predicate, `ClassNet`, so
that "every layout projects to a network" can be a theorem
(`GeoProjection.lean`, `phys_projects_to_network`).

Classes are truth-table masks (`Nat`, bit `k` = case `k`, `N` cases), not
vocabulary indices: the vocabulary is the predicate `Problem.vocab` on masks.

| Rust (`encode_network`) | Lean (`ClassNet`) |
|---|---|
| `Node::T(j)`, `S(j, h)`, `D(j)`, `R(j)` literals | `Net.nodes` (the present ones) |
| `rank` order encoding, `before(e, a, b)` | `Net.rank : Node → Nat`, `rank a < rank b`; lever sources `0 < rank b` |
| torch: a support `S(~t, h)` before it | `ClassNet.torch` (`Compl`) |
| `below`, `attach`, `rep_in` edge variables | `Net.below`, `Net.attach`, `Net.repIn` and their `_wf` fields |
| lever: exactly one `attach` | `ClassNet.attach_one` |
| `under` (at most one torch under the representative) | `Net.under : Node → Option Nat`, `ClassNet.under_wf` |
| strong cover per on-case of `h` | `ClassNet.strong` (`StrongSrc`) |
| contributor cover per on-case of `s` | `ClassNet.contrib` |
| dust support, dust sources (merged / default) | `ClassNet.dust_support`, `ClassNet.dust` (`DustSrc`) |
| `rep_dust` source variables | `Net.repDust`, `ClassNet.repDust_wf` |
| repeater source and support | `ClassNet.rep`, `ClassNet.rep_support` |
| outputs on `T`, `D` or `R` | `ClassNet.outputs` |
| cost totalizer | `Net.cost` (`nodeCost`: torch and repeater multiplicities) |

Differences that remain (Lean ⊂ or ⊃ Rust) are listed in the doc, section 4.
-/

namespace RedstoneFormal.Domain.Net

open Classical

/-- A network node: torch `T t`, block `S s h` (class `s`, strong mask `h`), dust `D d`,
repeater `R r`. -/
inductive Node where
  | T (t : Nat)
  | S (s h : Nat)
  | D (d : Nat)
  | R (r : Nat)
  deriving DecidableEq, Repr

/-- The class (mask) a node carries. -/
def Node.cls : Node → Nat
  | .T t => t
  | .S s _ => s
  | .D d => d
  | .R r => r

/-- `a ⊆ b` on the first `N` cases (`sub(x, y)` in Rust). -/
def Sub (N a b : Nat) : Prop := ∀ k, k < N → a.testBit k = true → b.testBit k = true

/-- `c` is the complement of `t` on the first `N` cases. -/
def Compl (N t c : Nat) : Prop := ∀ k, k < N → c.testBit k = !t.testBit k

/-- The instance: cases, lever classes, observed outputs, mode, vocabulary. -/
structure Problem where
  N : Nat
  inputs : List Nat
  outputs : List Nat
  merged : Bool
  vocab : Nat → Prop

/-- A candidate network: present nodes, ranks, and the edge variables of `encode_network`. -/
structure Net where
  nodes : List Node
  rank : Node → Nat
  /-- The torch class under a block node's representative (`under`). -/
  under : Node → Option Nat
  /-- `torch x below solid y`. -/
  below : Nat → Node → Prop
  /-- `lever x on solid y`. -/
  attach : Nat → Node → Prop
  /-- `repeater x into solid y`. -/
  repIn : Nat → Node → Prop
  /-- The dust source variable from repeater class `r` into dust class `d` (`rep_dust`). -/
  repDust : Nat → Nat → Prop

variable (P : Problem) (net : Net)

/-- A strong source of block node `y` on case `k`: the torch under its representative, an
attached lever, or a repeater facing it that is ranked before it. -/
def StrongSrc (y : Node) (k : Nat) : Prop :=
  ∃ x, x.testBit k = true ∧
    (net.under y = some x ∨ net.attach x y ∨ (net.repIn x y ∧ net.rank (.R x) < net.rank y))

/-- A source of dust node `D d` on case `k` (the `sources` list of `encode_network`). -/
def DustSrc (d k : Nat) : Prop :=
  ∃ x, x.testBit k = true ∧ (if P.merged then Sub P.N x d else x = d) ∧
    ((x ∈ P.inputs ∧ 0 < net.rank (.D d)) ∨
     (.T x ∈ net.nodes ∧ net.rank (.T x) < net.rank (.D d)) ∨
     net.repDust x d ∨
     (P.merged = true ∧ x ≠ d ∧ .D x ∈ net.nodes ∧ net.rank (.D x) < net.rank (.D d)) ∨
     (x ≠ 0 ∧ ∃ s, .S s x ∈ net.nodes ∧ net.rank (.S s x) < net.rank (.D d)))

/-- The clauses of `encode_network`, one field per clause family. -/
structure ClassNet : Prop where
  nodup : net.nodes.Nodup
  vocab : ∀ x ∈ net.nodes, P.vocab x.cls
  torch_ne : ∀ t, .T t ∈ net.nodes → t ≠ 0
  dust_ne : ∀ d, .D d ∈ net.nodes → d ≠ 0
  rep_ne : ∀ r, .R r ∈ net.nodes → r ≠ 0
  strong_sub : ∀ s h, .S s h ∈ net.nodes → Sub P.N h s
  /-- A torch has a support of the complement class, ranked before it. -/
  torch : ∀ t, .T t ∈ net.nodes →
    ∃ c h, Compl P.N t c ∧ .S c h ∈ net.nodes ∧ net.rank (.S c h) < net.rank (.T t)
  below_wf : ∀ x y, net.below x y →
    .T x ∈ net.nodes ∧ y ∈ net.nodes ∧ ∃ s h, y = .S s h ∧ Sub P.N x h
  attach_wf : ∀ x y, net.attach x y →
    x ∈ P.inputs ∧ y ∈ net.nodes ∧ ∃ s h, y = .S s h ∧ Sub P.N x h
  repIn_wf : ∀ x y, net.repIn x y →
    .R x ∈ net.nodes ∧ y ∈ net.nodes ∧ ∃ s h, y = .S s h ∧ Sub P.N x h
  /-- A lever hangs on exactly one block node. -/
  attach_one : ∀ i ∈ P.inputs, (∃ y, net.attach i y) ∧
    ∀ y y', net.attach i y → net.attach i y' → y = y'
  /-- The torch under the representative is a `below` edge ranked before the block. -/
  under_wf : ∀ y x, y ∈ net.nodes → net.under y = some x →
    net.below x y ∧ net.rank (.T x) < net.rank y
  strong : ∀ s h, .S s h ∈ net.nodes → ∀ k, k < P.N → h.testBit k = true →
    StrongSrc net (.S s h) k
  contrib : ∀ s h, .S s h ∈ net.nodes → ∀ k, k < P.N → s.testBit k = true →
    StrongSrc net (.S s h) k ∨
      ∃ x, x.testBit k = true ∧ .D x ∈ net.nodes ∧ Sub P.N x s ∧
        net.rank (.D x) < net.rank (.S s h)
  dust_support : ∀ d, .D d ∈ net.nodes → ∃ s h, .S s h ∈ net.nodes ∧ Sub P.N d s
  repDust_wf : ∀ r d, net.repDust r d →
    .R r ∈ net.nodes ∧ .D d ∈ net.nodes ∧ (if P.merged then Sub P.N r d else r = d) ∧
      net.rank (.R r) < net.rank (.D d)
  /-- Merged mode: every on-case has a source; default mode: the first on-case. -/
  dust : ∀ d, .D d ∈ net.nodes → ∀ k, k < P.N → d.testBit k = true →
    (P.merged = false → ∀ j, j < k → d.testBit j = false) → DustSrc P net d k
  /-- A repeater copies a node of its class (the first of a chain), ranked before it. -/
  rep : ∀ r, .R r ∈ net.nodes →
    (r ∈ P.inputs ∧ 0 < net.rank (.R r)) ∨
    (∃ h, .S r h ∈ net.nodes ∧ net.rank (.S r h) < net.rank (.R r)) ∨
    (.D r ∈ net.nodes ∧ net.rank (.D r) < net.rank (.R r)) ∨
    (.T r ∈ net.nodes ∧ net.rank (.T r) < net.rank (.R r))
  rep_support : ∀ r, .R r ∈ net.nodes → ∃ s h, .S s h ∈ net.nodes
  outputs : ∀ o ∈ P.outputs, .T o ∈ net.nodes ∨ .D o ∈ net.nodes ∨ .R o ∈ net.nodes

/-! ## Cost -/

/-- Block nodes with a `below` edge from torch class `t`. -/
noncomputable def belowTargets (t : Nat) : List Node :=
  net.nodes.filter fun y => decide (net.below t y)

/-- Targets of repeater class `r`: block nodes it faces and dust nodes it feeds. -/
noncomputable def repTargets (r : Nat) : List Node :=
  (net.nodes.filter fun y => decide (net.repIn r y)) ++
    (net.nodes.filter fun y => decide (∃ d, y = .D d ∧ net.repDust r d))

/-- Number of `below` edges from torch class `t` (edges into absent nodes are false in Rust). -/
noncomputable def belowCnt (t : Nat) : Nat := (belowTargets net t).length

/-- Number of targets of repeater class `r` (`rep_in` plus `rep_dust` edges). -/
noncomputable def repCnt (r : Nat) : Nat := (repTargets net r).length

/-- One unit per node, plus the extra torches and repeaters their targets need. -/
noncomputable def nodeCost : Node → Nat
  | .T t => 1 + (belowCnt net t - 1)
  | .R r => 1 + (repCnt net r - 1)
  | _ => 1

/-- The network cost beyond the levers (the totalizer input of `encode_network`). -/
noncomputable def cost : Nat := (net.nodes.map (nodeCost net)).sum

/-! ## Counting helpers -/

/-- Minimum of a list (`0` for the empty list). -/
def lmin : List Nat → Nat
  | [] => 0
  | [a] => a
  | a :: b :: l => min a (lmin (b :: l))

theorem lmin_le : ∀ (l : List Nat), ∀ a ∈ l, lmin l ≤ a
  | [], _, h => by cases h
  | [a], b, h => by simp at h; subst h; simp [lmin]
  | a :: b :: l, c, h => by
    simp only [lmin]
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.min_le_left _ _
    · exact Nat.le_trans (Nat.min_le_right _ _) (lmin_le (b :: l) c h)

theorem lmin_mem : ∀ (l : List Nat), l ≠ [] → lmin l ∈ l
  | [], h => absurd rfl h
  | [a], _ => by simp [lmin]
  | a :: b :: l, _ => by
    simp only [lmin]
    rcases Nat.le_total a (lmin (b :: l)) with h | h
    · rw [Nat.min_eq_left h]; exact List.mem_cons_self ..
    · rw [Nat.min_eq_right h]
      exact List.mem_cons_of_mem _ (lmin_mem (b :: l) (by simp))

/-- A filtered duplicate-free list is duplicate-free. -/
theorem nodup_filter {α : Type} {l : List α} (p : α → Bool) (h : l.Nodup) : (l.filter p).Nodup :=
  List.Pairwise.filter p h

/-- A map that is injective on the list keeps it duplicate-free. -/
theorem nodup_map_on {α β : Type} {l : List α} (f : α → β)
    (hf : ∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) (h : l.Nodup) : (l.map f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons a l ih =>
    rw [List.nodup_cons] at h
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih (fun x hx y hy => hf x (List.mem_cons_of_mem _ hx) y
      (List.mem_cons_of_mem _ hy)) h.2⟩
    intro hm
    obtain ⟨b, hb, hba⟩ := List.mem_map.1 hm
    have := hf b (List.mem_cons_of_mem _ hb) a (List.mem_cons_self ..) hba
    exact h.1 (this ▸ hb)

/-- Witness lists over distinct nodes, each inside its node's fiber, never overlap. -/
theorem nodup_flatMap_fiber {α β : Type} (tag : α → Option β) (wit : β → List α) :
    ∀ (ns : List β), ns.Nodup →
      (∀ x ∈ ns, (wit x).Nodup ∧ ∀ c ∈ wit x, tag c = some x) → (ns.flatMap wit).Nodup
  | [], _, _ => by simp
  | x :: ns, hn, hw => by
    rw [List.nodup_cons] at hn
    rw [List.flatMap_cons, List.nodup_append]
    refine ⟨(hw x (List.mem_cons_self ..)).1,
      nodup_flatMap_fiber tag wit ns hn.2 (fun y hy => hw y (List.mem_cons_of_mem _ hy)), ?_⟩
    intro a ha b hb hab
    subst hab
    obtain ⟨y, hy, hay⟩ := List.mem_flatMap.1 hb
    have h1 := (hw x (List.mem_cons_self ..)).2 a ha
    have h2 := (hw y (List.mem_cons_of_mem _ hy)).2 a hay
    rw [h1] at h2
    injection h2 with h2
    exact hn.1 (h2 ▸ hy)

/-- Duplicate removal (keeps the last copy). -/
def dedupL {α : Type} [DecidableEq α] : List α → List α
  | [] => []
  | a :: l => if a ∈ dedupL l then dedupL l else a :: dedupL l

theorem mem_dedupL {α : Type} [DecidableEq α] {x : α} : ∀ {l : List α}, x ∈ dedupL l ↔ x ∈ l
  | [] => by simp [dedupL]
  | a :: l => by
    simp only [dedupL]
    split
    · next h =>
      rw [mem_dedupL, List.mem_cons]
      constructor
      · exact Or.inr
      · rintro (rfl | hx)
        · exact mem_dedupL.1 h
        · exact hx
    · rw [List.mem_cons, List.mem_cons, mem_dedupL]

theorem nodup_dedupL {α : Type} [DecidableEq α] : ∀ (l : List α), (dedupL l).Nodup
  | [] => List.nodup_nil
  | a :: l => by
    simp only [dedupL]
    split
    · exact nodup_dedupL l
    · next h => exact List.nodup_cons.2 ⟨h, nodup_dedupL l⟩

/-- A list with a member satisfying `p` has one of least `f` among those. -/
theorem exists_min {α : Type} (f : α → Nat) (p : α → Prop) :
    ∀ (l : List α), (∃ a ∈ l, p a) → ∃ a ∈ l, p a ∧ ∀ b ∈ l, p b → f a ≤ f b
  | [], ⟨_, h, _⟩ => by cases h
  | a :: l, ⟨b, hb, hpb⟩ => by
    by_cases hl : ∃ c ∈ l, p c
    · obtain ⟨m, hm, hpm, hmin⟩ := exists_min f p l hl
      by_cases hpa : p a ∧ f a ≤ f m
      · refine ⟨a, List.mem_cons_self .., hpa.1, ?_⟩
        intro c hc hpc
        rcases List.mem_cons.1 hc with rfl | hc
        · exact Nat.le_refl _
        · exact Nat.le_trans hpa.2 (hmin c hc hpc)
      · refine ⟨m, List.mem_cons_of_mem _ hm, hpm, ?_⟩
        intro c hc hpc
        rcases List.mem_cons.1 hc with rfl | hc
        · by_cases hp : p c
          · exact Nat.le_of_lt (Nat.lt_of_not_le fun h => hpa ⟨hp, h⟩)
          · exact absurd hpc hp
        · exact hmin c hc hpc
    · have hpa : p a := by
        rcases List.mem_cons.1 hb with rfl | hb
        · exact hpb
        · exact absurd ⟨b, hb, hpb⟩ hl
      refine ⟨a, List.mem_cons_self .., hpa, ?_⟩
      intro c hc hpc
      rcases List.mem_cons.1 hc with rfl | hc
      · exact Nat.le_refl _
      · exact absurd ⟨c, hc, hpc⟩ hl

/-! ## Rank compression

`encode_network` gives each rank `levels = budget - n` order-encoding variables, so a
rank lies in `0..levels`, every ranked node has rank `≥ 1`, and a source's rank is
`< levels`. `ClassNet` ranks are unbounded naturals. Re-ranking by "one plus the number
of present nodes ranked strictly lower" keeps every clause and puts every present node
in `1..nodes.length ≤ cost`, so a `ClassNet` of cost `≤ budget` also satisfies the Rust
rank range.
-/

/-- Strictly fewer elements pass a stronger filter when one element passes only the weaker. -/
theorem length_filter_lt {α : Type} (p q : α → Bool) :
    ∀ (l : List α), (∀ x ∈ l, p x = true → q x = true) → (∃ x ∈ l, q x = true ∧ p x = false) →
      (l.filter p).length < (l.filter q).length
  | [], _, ⟨_, h, _⟩ => by cases h
  | a :: l, himp, ⟨x, hx, hqx, hpx⟩ => by
    have himp' : ∀ y ∈ l, p y = true → q y = true := fun y hy => himp y (List.mem_cons_of_mem _ hy)
    have hle : (l.filter p).length ≤ (l.filter q).length := by
      clear hx hqx hpx himp
      induction l with
      | nil => simp
      | cons b l ih =>
        have hb := himp' b (List.mem_cons_self ..)
        have ih' := ih (fun y hy => himp' y (List.mem_cons_of_mem _ hy))
        simp only [List.filter_cons]
        cases hpb : p b <;> cases hqb : q b <;> simp_all <;> omega
    rcases List.mem_cons.1 hx with rfl | hx
    · simp only [List.filter_cons, hqx, hpx, ite_true]
      simp; omega
    · have ih := length_filter_lt p q l himp' ⟨x, hx, hqx, hpx⟩
      simp only [List.filter_cons]
      cases hpa : p a
      · cases hqa : q a <;> simp <;> omega
      · rw [himp a (List.mem_cons_self ..) hpa]; simp; omega

/-- The compressed rank. -/
noncomputable def crank (x : Node) : Nat :=
  1 + (net.nodes.filter fun y => decide (net.rank y < net.rank x)).length

theorem crank_lt {a b : Node} (ha : a ∈ net.nodes) (h : net.rank a < net.rank b) :
    crank net a < crank net b := by
  unfold crank
  have := length_filter_lt (fun y => decide (net.rank y < net.rank a))
    (fun y => decide (net.rank y < net.rank b)) net.nodes
    (fun y _ hy => by simp only [decide_eq_true_eq] at hy ⊢; omega)
    ⟨a, ha, by simpa using h, by simp⟩
  omega

theorem crank_le {x : Node} (hx : x ∈ net.nodes) : crank net x ≤ net.nodes.length := by
  unfold crank
  have := length_filter_lt (fun y => decide (net.rank y < net.rank x)) (fun _ => true) net.nodes
    (fun _ _ _ => rfl) ⟨x, hx, rfl, by simp⟩
  have ht : (net.nodes.filter fun _ => true) = net.nodes := List.filter_eq_self.2 (fun _ _ => rfl)
  rw [ht] at this
  omega

/-- The network with compressed ranks. -/
noncomputable def compress : Net := { net with rank := crank net }

theorem nodes_le_cost : net.nodes.length ≤ cost net := by
  unfold cost
  have h : ∀ (l : List Node), l.length ≤ (l.map (nodeCost net)).sum := by
    intro l
    induction l with
    | nil => simp
    | cons x l ih =>
      have : 1 ≤ nodeCost net x := by cases x <;> simp [nodeCost] <;> omega
      simp only [List.length_cons, List.map_cons, List.sum_cons]
      omega
  exact h _

/-- **Rank compression.** A `ClassNet` keeps its clauses and cost with ranks in `1..cost`. -/
theorem compress_classNet {P : Problem} {net : Net} (h : ClassNet P net) :
    ClassNet P (compress net) ∧ cost (compress net) = cost net ∧
      ∀ x ∈ (compress net).nodes, 1 ≤ (compress net).rank x ∧ (compress net).rank x ≤ cost net := by
  have mono : ∀ a b, a ∈ net.nodes → net.rank a < net.rank b →
      (compress net).rank a < (compress net).rank b := fun a b ha hab => crank_lt net ha hab
  have pos : ∀ b, 0 < (compress net).rank b := fun b => by
    show 0 < crank net b; unfold crank; omega
  have hstrong : ∀ y k, StrongSrc net y k → StrongSrc (compress net) y k := by
    rintro y k ⟨x, hx, hu | ha | ⟨hr, hlt⟩⟩
    · exact ⟨x, hx, Or.inl hu⟩
    · exact ⟨x, hx, Or.inr (Or.inl ha)⟩
    · exact ⟨x, hx, Or.inr (Or.inr ⟨hr, mono _ _ (h.repIn_wf _ _ hr).1 hlt⟩)⟩
  refine ⟨{
    nodup := h.nodup
    vocab := h.vocab
    torch_ne := h.torch_ne
    dust_ne := h.dust_ne
    rep_ne := h.rep_ne
    strong_sub := h.strong_sub
    torch := fun t ht => by
      obtain ⟨c, hh, hc, hs, hlt⟩ := h.torch t ht
      exact ⟨c, hh, hc, hs, mono _ _ hs hlt⟩
    below_wf := h.below_wf
    attach_wf := h.attach_wf
    repIn_wf := h.repIn_wf
    attach_one := h.attach_one
    under_wf := fun y x hy hu => by
      obtain ⟨hb, hlt⟩ := h.under_wf y x hy hu
      exact ⟨hb, mono _ _ (h.below_wf _ _ hb).1 hlt⟩
    strong := fun s hh hy k hk hb => hstrong _ _ (h.strong s hh hy k hk hb)
    contrib := fun s hh hy k hk hb => by
      rcases h.contrib s hh hy k hk hb with hs | ⟨x, hx, hd, hsub, hlt⟩
      · exact Or.inl (hstrong _ _ hs)
      · exact Or.inr ⟨x, hx, hd, hsub, mono _ _ hd hlt⟩
    dust_support := h.dust_support
    repDust_wf := fun r d hr => by
      obtain ⟨h1, h2, h3, hlt⟩ := h.repDust_wf r d hr
      exact ⟨h1, h2, h3, mono _ _ h1 hlt⟩
    dust := fun d hd k hk hb hdef => by
      obtain ⟨x, hx, hm, hsrc⟩ := h.dust d hd k hk hb hdef
      refine ⟨x, hx, hm, ?_⟩
      rcases hsrc with ⟨hi, -⟩ | ⟨ht, hlt⟩ | hr | ⟨hm', hne, hdx, hlt⟩ | ⟨hne, s, hs, hlt⟩
      · exact Or.inl ⟨hi, pos _⟩
      · exact Or.inr (Or.inl ⟨ht, mono _ _ ht hlt⟩)
      · exact Or.inr (Or.inr (Or.inl hr))
      · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨hm', hne, hdx, mono _ _ hdx hlt⟩)))
      · exact Or.inr (Or.inr (Or.inr (Or.inr ⟨hne, s, hs, mono _ _ hs hlt⟩)))
    rep := fun r hr => by
      rcases h.rep r hr with ⟨hi, -⟩ | ⟨hh, hs, hlt⟩ | ⟨hd, hlt⟩ | ⟨ht, hlt⟩
      · exact Or.inl ⟨hi, pos _⟩
      · exact Or.inr (Or.inl ⟨hh, hs, mono _ _ hs hlt⟩)
      · exact Or.inr (Or.inr (Or.inl ⟨hd, mono _ _ hd hlt⟩))
      · exact Or.inr (Or.inr (Or.inr ⟨ht, mono _ _ ht hlt⟩))
    rep_support := h.rep_support
    outputs := h.outputs }, rfl, ?_⟩
  intro x hx
  exact ⟨pos x, Nat.le_trans (crank_le net hx) (nodes_le_cost net)⟩

end RedstoneFormal.Domain.Net
