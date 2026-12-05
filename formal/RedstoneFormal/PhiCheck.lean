import RedstoneFormal.PhiBridge
import RedstoneFormal.TickExamples

/-!
# Finite checkers for the geometric Φ hypotheses

For a world given by finitely many cells, each hypothesis of S-a, of
`staged_of_timing` and of `EagerPhi` reduces to a Boolean check over the cells
that the kernel evaluates with `decide`. Every check comes with its soundness
lemma; nothing here is trusted beyond the kernel.
-/

namespace RedstoneFormal

deriving instance DecidableEq for Feed

end RedstoneFormal

namespace RedstoneFormal.Geo

open Physics

def allSources : List Source := [.dust, .torch, .repeater, .solid, .switch]
def allSinks : List Sink := [.dust, .repeater, .solid]

theorem mem_allSources (f : Source) : f ∈ allSources := by cases f <;> simp [allSources]
theorem mem_allSinks (j : Sink) : j ∈ allSinks := by cases j <;> simp [allSinks]

theorem forall_of_cells {w : World} {cells : List Pos} (hfin : FiniteWorld w cells)
    {P : Pos → Prop} (hair : ∀ c, w c = .air → P c) (h : ∀ c ∈ cells, P c) : ∀ c, P c := by
  intro c
  by_cases hc : c ∈ cells
  · exact h c hc
  · exact hair c (hfin c hc)

theorem feeds_src_ne_air {w : World} {s t : Pos} {f : Source} {j : Sink}
    (h : feeds w s t f j = true) : w s ≠ .air := by
  intro ha
  cases f <;> cases j <;> simp [feeds, ha, hard, Block.isDust, Block.isTorch, Block.isSolid] at h

theorem feeds_dst_ne_air {w : World} (hS : Support w) {s t : Pos} {f : Source} {j : Sink}
    (h : feeds w s t f j = true) : w t ≠ .air := by
  intro ha
  cases f with
  | dust =>
    cases j with
    | dust => simp [feeds, ha, Block.isDust] at h
    | repeater => simp [feeds, ha] at h
    | solid =>
      simp only [feeds, Bool.and_eq_true, Bool.or_eq_true, beq_pos, List.any_eq_true] at h
      obtain ⟨hd, h | ⟨d, -, ⟨-, h⟩⟩⟩ := h
      · subst h
        have := hS.dust s (isDust_iff.1 hd)
        rw [ha] at this; simp [Block.isSolid] at this
      · rw [ha] at h; simp [Block.isSolid] at h
  | torch => cases j <;> simp [feeds, ha, Block.isDust, Block.isSolid] at h
  | repeater =>
    simp only [feeds] at h
    split at h
    · cases j <;> simp_all [Block.isSolid, Block.isDust]
    · simp at h
  | solid => cases j <;> simp [feeds, ha, Block.isDust] at h
  | switch =>
    simp only [feeds] at h
    split at h
    next a hsw =>
      cases j with
      | solid =>
        rw [beq_pos] at h; subst h
        have := hS.switch s a hsw
        rw [ha] at this; simp [Block.isSolid] at this
      | dust => simp [ha, Block.isDust] at h
      | repeater => simp [ha] at h
    next => simp at h

/-- Both ends of a feed are cells of a finite world with the placement rules. -/
theorem feeds_mem {w : World} {cells : List Pos} (hfin : FiniteWorld w cells) (hS : Support w)
    {s t : Pos} {f : Source} {j : Sink} (h : feeds w s t f j = true) : s ∈ cells ∧ t ∈ cells := by
  constructor
  · refine Classical.byContradiction fun hc => ?_; exact feeds_src_ne_air h (hfin s hc)
  · refine Classical.byContradiction fun hc => ?_; exact feeds_dst_ne_air hS h (hfin t hc)

section Checks

variable {Case : Type} (w : World) (cells : List Pos) (cases : List Case)

def supportCheck : Bool :=
  cells.all fun c =>
    match w c with
    | .dust => (w (c.step .down)).isSolid
    | .repeater _ => (w (c.step .down)).isSolid
    | .torch a => (w (c.step a.dir)).isSolid
    | .switch a => (w (c.step a.dir)).isSolid
    | _ => true

variable (pw : Case → Pos → Bool)

def soundCheck (m : Mode) : Bool :=
  cells.all fun s => cells.all fun t => allSources.all fun f => allSinks.all fun j =>
    !feeds w s t f j || cases.all fun q =>
      let del := if f = .solid ∧ j = .dust then strong w (pw q) s else pw q s
      (!m.forward f j || !del || pw q t) && (!m.reverse f j || !pw q t || del)

def torchCheck : Bool :=
  cells.all fun t =>
    match w t with
    | .torch a => cases.all fun q => pw q t == !pw q (t.step a.dir)
    | _ => true

def solidCoveredCheck : Bool :=
  cells.all fun b => !(w b == .solid) || cases.all fun q =>
    !pw q b || cells.any fun s => allSources.any fun f => feeds w s b f .solid && pw q s

def repeaterCoveredCheck : Bool :=
  cells.all fun r =>
    match w r with
    | .repeater _ => cases.all fun q =>
        !pw q r || cells.any fun s => allSources.any fun f => feeds w s r f .repeater
    | _ => true

/-- `Reach15` checked at a smaller radius `K ≤ 14`. -/
def reachCheck (K : Nat) : Bool :=
  decide (K ≤ 14) && cells.all fun c => !(w c).isDust || cases.all fun q =>
    !pw q c || reach w (pw q) K c

end Checks

section Sound

variable {Case : Type} {w : World} {cells : List Pos} {cases : List Case}
  {pw : Case → Pos → Bool}

theorem support_of_check (hfin : FiniteWorld w cells) (h : supportCheck w cells = true) :
    Support w := by
  have hc : ∀ c, (match w c with
      | .dust => (w (c.step .down)).isSolid
      | .repeater _ => (w (c.step .down)).isSolid
      | .torch a => (w (c.step a.dir)).isSolid
      | .switch a => (w (c.step a.dir)).isSolid
      | _ => true) = true :=
    forall_of_cells hfin (fun c ha => by simp [ha]) (fun c hc => List.all_eq_true.1 h c hc)
  refine ⟨fun c hd => ?_, fun c d hr => ?_, fun c a ht => ?_, fun c a hs => ?_⟩ <;>
    have := hc c <;> simp_all

theorem sound_of_check {m : Mode} (hfin : FiniteWorld w cells) (hS : Support w)
    (hcases : ∀ q, q ∈ cases) (h : soundCheck w cells cases pw m = true) :
    (toElectrical w pw).Soundness m := by
  intro e q hfeed _
  obtain ⟨s, t, f, j⟩ := e
  have hfeed' : feeds w s t f j = true := hfeed
  obtain ⟨hs, ht⟩ := feeds_mem hfin hS hfeed'
  have := List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1
    (List.all_eq_true.1 h s hs) t ht) f (mem_allSources f)) j (mem_allSinks j)
  simp only [hfeed', Bool.not_true, Bool.false_or, List.all_eq_true] at this
  have hq := this q (hcases q)
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at hq
  simp only [Electrical.delivered, toElectrical]
  constructor
  · intro hf hd
    rcases hq.1 with (h1 | h1) | h1
    · rw [hf] at h1; cases h1
    · split at h1 <;> simp_all
    · exact h1
  · intro hr hp
    rcases hq.2 with (h1 | h1) | h1
    · rw [hr] at h1; cases h1
    · rw [hp] at h1; cases h1
    · split at h1 <;> simp_all

theorem torch_of_check (hfin : FiniteWorld w cells) (hcases : ∀ q, q ∈ cases)
    (h : torchCheck w cells cases pw = true) : TorchRule (toElectrical w pw) (torchesOf w) := by
  intro t q ht
  simp only [torchesOf] at ht
  obtain ⟨a, ha⟩ := isTorch_iff.1 ht
  have htc : t ∈ cells := by refine Classical.byContradiction fun hc => ?_; rw [hfin t hc] at ha; cases ha
  have := List.all_eq_true.1 h t htc
  simp only [ha, List.all_eq_true, beq_iff_eq] at this
  have hq := this q (hcases q)
  simp only [toElectrical, torchesOf, ha]
  rw [hq]; cases pw q (t.step a.dir) <;> simp

theorem phiSA_of_check {m : Mode} (hfin : FiniteWorld w cells) (hS : Support w)
    (hcases : ∀ q, q ∈ cases)
    (h : (soundCheck w cells cases pw m && torchCheck w cells cases pw &&
      solidCoveredCheck w cells cases pw && repeaterCoveredCheck w cells cases pw) = true) :
    PhiSA m w pw := by
  simp only [Bool.and_eq_true] at h
  obtain ⟨⟨⟨hs, ht⟩, hsc⟩, hrc⟩ := h
  refine ⟨sound_of_check hfin hS hcases hs, torch_of_check hfin hcases ht, ?_, ?_⟩
  · intro q b hb hp
    have hbc : b ∈ cells := by refine Classical.byContradiction fun hc => ?_; rw [hfin b hc] at hb; cases hb
    have := List.all_eq_true.1 hsc b hbc
    simp only [hb, beq_self_eq_true, Bool.not_true, Bool.false_or, List.all_eq_true] at this
    have hq := this q (hcases q)
    simp only [hp, Bool.not_true, Bool.false_or, List.any_eq_true, Bool.and_eq_true] at hq
    obtain ⟨s, -, f, -, hfeed, hps⟩ := hq
    exact ⟨s, f, hfeed, hps⟩
  · intro q r d hr hp
    have hrc' : r ∈ cells := by refine Classical.byContradiction fun hc => ?_; rw [hfin r hc] at hr; cases hr
    have := List.all_eq_true.1 hrc r hrc'
    simp only [hr, List.all_eq_true] at this
    have hq := this q (hcases q)
    simp only [hp, Bool.not_true, Bool.false_or, List.any_eq_true] at hq
    obtain ⟨s, -, f, -, hfeed⟩ := hq
    exact ⟨s, f, hfeed⟩

theorem reach15_of_check {K : Nat} (hfin : FiniteWorld w cells) (hcases : ∀ q, q ∈ cases)
    (h : reachCheck w cells cases pw K = true) : Reach15 w pw := by
  intro q c hc hp
  simp only [reachCheck, Bool.and_eq_true, decide_eq_true_eq] at h
  have hcc : c ∈ cells := by refine Classical.byContradiction fun hn => ?_; rw [hfin c hn] at hc; cases hc
  have := List.all_eq_true.1 h.2 c hcc
  simp only [hc, Block.isDust, Bool.not_true, Bool.false_or, List.all_eq_true] at this
  have hq := this q (hcases q)
  simp only [hp, Bool.not_true, Bool.false_or] at hq
  exact reach_mono h.1 hq

end Sound

/-! ## Stage checks (timing) -/

section StageChecks

variable {w : World} {cells : List Pos} {stage : Pos → Nat}

def stagedCheck (w : World) (cells : List Pos) (stage : Pos → Nat) : Bool :=
  cells.all fun s => cells.all fun t => allSources.all fun f => allSinks.all fun j =>
    !feeds w s t f j || (decide (stage s ≤ stage t) && (j != .repeater || decide (stage s < stage t)))

def torchStagedCheck (w : World) (cells : List Pos) (stage : Pos → Nat) : Bool :=
  cells.all fun t =>
    match w t with
    | .torch a => decide (stage (t.step a.dir) < stage t)
    | _ => true

theorem feedsStaged_of_check (hfin : FiniteWorld w cells) (hS : Support w)
    (h : stagedCheck w cells stage = true) : FeedsStaged w stage := by
  intro s t f j hfeed
  obtain ⟨hs, ht⟩ := feeds_mem hfin hS hfeed
  have := List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1
    (List.all_eq_true.1 h s hs) t ht) f (mem_allSources f)) j (mem_allSinks j)
  simp only [hfeed, Bool.not_true, Bool.false_or, Bool.and_eq_true, decide_eq_true_eq,
    Bool.or_eq_true, bne_iff_ne, ne_eq] at this
  refine ⟨this.1, fun hj => ?_⟩
  rcases this.2 with h1 | h1
  · exact absurd hj h1
  · exact h1

theorem torchStaged_of_check (hfin : FiniteWorld w cells)
    (h : torchStagedCheck w cells stage = true) : TorchStaged w stage := by
  intro t a ht
  have htc : t ∈ cells := by
    refine Classical.byContradiction fun hc => ?_; rw [hfin t hc] at ht; cases ht
  have := List.all_eq_true.1 h t htc
  simpa [ht] using this

end StageChecks

/-! ## Justifications given by lists -/

/-- A natural-number labelling given by a list (default `0`). -/
def lookupNat (l : List (Pos × Nat)) (c : Pos) : Nat :=
  ((l.find? (fun x => x.1 == c)).map (·.2)).getD 0

theorem lookupNat_le {l : List (Pos × Nat)} {B : Nat} (h : l.all (fun x => decide (x.2 ≤ B)) = true)
    (c : Pos) : lookupNat l c ≤ B := by
  unfold lookupNat
  cases hf : l.find? (fun x => x.1 == c) with
  | none => simp
  | some x =>
    have := List.all_eq_true.1 h x (List.mem_of_find?_eq_some hf)
    simpa using this

/-- A justification with a listed `Contrib`, listed ranks and stages, nothing given or off. -/
def listJ (contrib : List (Feed Pos)) (rank stage : List (Pos × Nat)) : Justification Pos where
  contrib e := e ∈ contrib
  rank := lookupNat rank
  stage := lookupNat stage
  given _ := False
  unpowered _ := False

section OrderChecks

variable {Case : Type} {w : World} {cells : List Pos} {cases : List Case}
  {pw : Case → Pos → Bool} {contrib : List (Feed Pos)} {rank stage : List (Pos × Nat)}

/-- Every contribution is a feed, raises the stage into repeaters and otherwise the rank. -/
def orderCheck (w : World) (contrib : List (Feed Pos)) (rank stage : List (Pos × Nat)) : Bool :=
  contrib.all fun e => feeds w e.src e.dst e.source e.sink &&
    (e.sink != .repeater || decide (lookupNat stage e.src < lookupNat stage e.dst)) &&
    (e.sink == .repeater ||
      (decide (lookupNat rank e.src < lookupNat rank e.dst) &&
        decide (lookupNat stage e.src ≤ lookupNat stage e.dst)))

def isWireB (b : Block) : Bool :=
  match b with
  | .dust | .repeater _ => true
  | _ => false

def coverageCheck (w : World) (cells : List Pos) (cases : List Case) (pw : Case → Pos → Bool)
    (contrib : List (Feed Pos)) : Bool :=
  cells.all fun c =>
    (!isWireB (w c) || contrib.any (fun e => e.dst == c && e.sink != .solid)) &&
    (!(w c == .solid) || cases.all fun q =>
      !pw q c || contrib.any (fun e => e.dst == c && e.sink == .solid && pw q e.src))

theorem order_of_check (cfg : OrderConfig) (h : orderCheck w contrib rank stage = true) :
    OrderRules cfg (toElectrical w pw) (listJ contrib rank stage) := by
  intro e _ he
  have := List.all_eq_true.1 h e he
  simp only [Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq, beq_iff_eq,
    decide_eq_true_eq] at this
  obtain ⟨⟨hf, h1⟩, h2⟩ := this
  refine ⟨hf, fun hj _ _ => ?_, fun hj _ => ?_, fun hj _ _ => ?_, fun _ h => h⟩
  · rcases h1 with h1 | h1
    · exact absurd hj h1
    · exact h1
  · rcases h2 with h2 | h2
    · exact absurd h2 hj
    · exact h2.1
  · rcases h2 with h2 | h2
    · exact absurd h2 hj
    · exact h2.2

theorem coverage_of_check (hfin : FiniteWorld w cells) (hcases : ∀ q, q ∈ cases)
    (h : coverageCheck w cells cases pw contrib = true) :
    Coverage (toElectrical w pw) (kindsOf w) (listJ contrib rank stage) := by
  intro c _
  by_cases hc : c ∈ cells
  · have := List.all_eq_true.1 h c hc
    simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.any_eq_true,
      bne_iff_ne, ne_eq, beq_iff_eq, List.all_eq_true] at this
    obtain ⟨h1, h2⟩ := this
    constructor
    · intro hw _
      rcases h1 with h1 | ⟨e, he, hd, hj⟩
      · rcases hw with hw | ⟨d, hw⟩ <;> simp [hw, isWireB] at h1
      · exact ⟨e, he, hd, hj⟩
    · intro q hp hs
      simp only [kindsOf] at hs
      rcases h2 with h2 | h2
      · simp [hs] at h2
      · have hq := h2 q (hcases q)
        simp only [toElectrical] at hp
        rcases hq with hq | ⟨e, he, ⟨hd, hj⟩, hps⟩
        · rw [hp] at hq; cases hq
        · exact ⟨e, he, hd, hj, hps⟩
  · have ha := hfin c hc
    constructor
    · intro hw; rcases hw with hw | ⟨d, hw⟩ <;> rw [ha] at hw <;> cases hw
    · intro q _ hs; simp only [kindsOf, ha] at hs; cases hs

theorem kinds_of_check (hcases : ∀ q, q ∈ cases)
    (hpw : ∀ q c, pw q c = true → c ∈ cells)
    (h : (cells.all fun c => cases.all fun q => !pw q c || !(w c == .air)) = true) :
    KindsCover (toElectrical w pw) (kindsOf w) (torchesOf w) := by
  intro q c hp
  simp only [toElectrical] at hp
  have := List.all_eq_true.1 (List.all_eq_true.1 h c (hpw q c hp)) q (hcases q)
  simp only [hp, Bool.not_true, Bool.false_or, Bool.not_eq_true', beq_eq_false_iff_ne,
    ne_eq] at this
  simp only [kindsOf, torchesOf]
  cases hw : w c with
  | air => exact absurd hw this
  | solid => exact Or.inl rfl
  | dust => exact Or.inr (Or.inl (Or.inl rfl))
  | torch a => exact Or.inr (Or.inr (Or.inl (by simp [Block.isTorch])))
  | repeater d => exact Or.inr (Or.inl (Or.inr ⟨d, rfl⟩))
  | switch a => exact Or.inr (Or.inr (Or.inr ⟨a, rfl⟩))

theorem torchStage_of_check (hfin : FiniteWorld w cells) (cfg : OrderConfig)
    (h : torchStagedCheck w cells (lookupNat stage) = true) :
    TorchStage cfg (torchesOf w) (listJ contrib rank stage) := by
  intro t ht _ _
  obtain ⟨a, ha⟩ := isTorch_iff.1 ht
  have := torchStaged_of_check hfin h t a ha
  simpa [listJ, torchesOf, ha] using this

theorem bounded_of_check (cfg : OrderConfig)
    (hr : rank.all (fun x => decide (x.2 ≤ cfg.rankLevels)) = true)
    (hs : stage.all (fun x => decide (x.2 ≤ cfg.stageLevels)) = true) :
    Bounded cfg (listJ contrib rank stage) :=
  fun c => ⟨lookupNat_le hr c, lookupNat_le hs c⟩

end OrderChecks

end RedstoneFormal.Geo
