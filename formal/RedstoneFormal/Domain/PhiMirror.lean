import RedstoneFormal.MergedDust
import RedstoneFormal.OptCertificate
import RedstoneFormal.Domain.MirrorY

/-!
# Track T3b: the Lean Φ is closed under the box mirrors

The mirror lex-leader rule of the Exact placer (`box_symmetry`, `dsl::mirror_tuples`)
keeps, among a layout and its x, y and xy box mirror images, only the lexicographically
least. It keeps the optimum when (1) the mirrors keep the cost and (2) the set `S` of
Φ layouts is closed under each mirror (`lex_leader_preserving`). S0 invariance
(`Mirror.settled_mirror_iff`, `MirrorY`, `MirrorXY`) is about the physical answer set V,
not about `S`. This file proves (2) for the Lean transcription of Φ.

**Abstract layer.** `elecMap`, `justMap`, `kindsMap`, `torchesMap` move an electrical
solution, its justification, kinds and torches along an involution `σ` of cells.
`eagerPhi_map` (the eager fragment `EagerPhi` of `Order.lean`, any mode and order
configuration), `timing_map` (rule "타이밍") and `founded_strong_map` (the lazy loop
clauses: foundedness in the strong power graph, equivalent to every region cut by
`founded_iff_regionCut`) are preserved. No geometry is read.

**Geometric layer.** `HInv` is a horizontal involution of positions with the matching
permutation of the four horizontal directions (up and down fixed). `img` mirrors a world
(every torch, lever and repeater turned). `feeds_img`, `hard_img`, `strong_img` show the
six rsdsl rules "전원 관계: …" and `Strong`/`Hard` commute with the mirror, so
`toElectrical`, `kindsOf` and `torchesOf` of the image are the mapped ones
(`toElectrical_img`, `kindsOf_img`, `torchesOf_img`). The placement rules (`Support`),
the repeater side-lock ban and the switch side ban (`NoRepeaterLock`, `NoSwitchSide`,
transcribed here from rsdsl) and the merged-dust per-case clause (`DustCovered`) are
preserved too.

**Instances and pins.** `PhiSol` bundles the transcription for one instance `P`
(box, lever sites per input class, output sites): `PhiSol.map` sends a solution of `P`
to a solution of the mirrored instance `P.map H` (levers and outputs mirrored). For the
free instance (`freePins`: default boundary lever sites, outputs anywhere in the box)
the three box mirrors fix the instance (`freePins_map_x`, `_y`, `_xy`), so the Φ layout
set is closed (`phiSet_closed_x`, `_y`, `_xy`), the block count is unchanged
(`blocks_x`, `_y`, `_xy`), and the mirror rule keeps the optimum relative to the Lean Φ
(`mirror_rule_preserving`).
-/

namespace RedstoneFormal.Domain.PhiMirror

open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo

/-! ## Abstract layer: moving a solution along an involution of cells -/

section Transport

variable {Cell Case : Type} (σ : Cell → Cell)

/-- A relation with both ends moved by `σ`. -/
def feedMap (e : Feed Cell) : Feed Cell := ⟨σ e.src, σ e.dst, e.source, e.sink⟩

/-- The electrical solution read through `σ`: cell `c` carries what `σ c` carried. -/
def elecMap (E : Electrical Cell Case) : Electrical Cell Case where
  feeds e := E.feeds (feedMap σ e)
  powered q c := E.powered q (σ c)
  strong q c := E.strong q (σ c)
  cut s t := E.cut (σ s) (σ t)

def justMap (J : Justification Cell) : Justification Cell where
  contrib e := J.contrib (feedMap σ e)
  rank c := J.rank (σ c)
  stage c := J.stage (σ c)
  given c := J.given (σ c)
  unpowered c := J.unpowered (σ c)

def kindsMap (K : Kinds Cell) : Kinds Cell where
  solid c := K.solid (σ c)
  wire c := K.wire (σ c)
  switch c := K.switch (σ c)

def torchesMap (T : Torches Cell) : Torches Cell where
  torch c := T.torch (σ c)
  support c := σ (T.support (σ c))

variable {σ}

theorem feedMap_feedMap (hσ : ∀ c, σ (σ c) = c) (e : Feed Cell) : feedMap σ (feedMap σ e) = e := by
  cases e; simp only [feedMap, hσ]

theorem elecMap_feeds (hσ : ∀ c, σ (σ c) = c) (E : Electrical Cell Case) (e : Feed Cell) :
    (elecMap σ E).feeds (feedMap σ e) ↔ E.feeds e := by
  show E.feeds (feedMap σ (feedMap σ e)) ↔ E.feeds e
  rw [feedMap_feedMap hσ]

theorem elecMap_isOpen (hσ : ∀ c, σ (σ c) = c) (E : Electrical Cell Case) (e : Feed Cell) :
    (elecMap σ E).isOpen (feedMap σ e) ↔ E.isOpen e := by
  show (e.sink ≠ .solid ∧ E.cut (σ (σ e.src)) (σ (σ e.dst))) ↔ E.isOpen e
  rw [hσ, hσ]; rfl

/-- **The eager fragment of Φ is invariant under relabelling cells by an involution.** -/
theorem eagerPhi_map (hσ : ∀ c, σ (σ c) = c) {m : Mode} {cfg : OrderConfig} {K : Kinds Cell}
    {T : Torches Cell} {E : Electrical Cell Case} {J : Justification Cell}
    (h : EagerPhi m cfg K T E J) :
    EagerPhi m cfg (kindsMap σ K) (torchesMap σ T) (elecMap σ E) (justMap σ J) where
  sound e q hf ho := h.sound (feedMap σ e) q hf ho
  torch t q ht := by
    show E.powered q (σ t) ↔ ¬ E.powered q (σ (σ (T.support (σ t))))
    rw [hσ]; exact h.torch (σ t) q ht
  strong q b hb := by
    obtain ⟨e, hf, hd, hs, hp⟩ := h.strong q (σ b) hb
    refine ⟨feedMap σ e, (elecMap_feeds hσ E e).2 hf, ?_, hs, ?_⟩
    · show σ e.dst = b
      rw [hd, hσ]
    · show E.powered q (σ (σ e.src))
      rw [hσ]; exact hp
  order e hg hc := h.order (feedMap σ e) hg hc
  torchStage t ht hon hg := by
    show J.stage (σ (σ (T.support (σ t)))) < J.stage (σ t)
    rw [hσ]; exact h.torchStage (σ t) ht hon hg
  bounded c := h.bounded (σ c)
  coverage c hg := by
    obtain ⟨h1, h2⟩ := h.coverage (σ c) hg
    refine ⟨fun hw hu => ?_, fun q hp hs => ?_⟩
    · obtain ⟨e, hJ, hd, hj⟩ := h1 hw hu
      refine ⟨feedMap σ e, ?_, ?_, hj⟩
      · show J.contrib (feedMap σ (feedMap σ e))
        rw [feedMap_feedMap hσ]; exact hJ
      · show σ e.dst = c
        rw [hd, hσ]
    · obtain ⟨e, hJ, hd, hj, hp'⟩ := h2 q hp hs
      refine ⟨feedMap σ e, ?_, ?_, hj, ?_⟩
      · show J.contrib (feedMap σ (feedMap σ e))
        rw [feedMap_feedMap hσ]; exact hJ
      · show σ e.dst = c
        rw [hd, hσ]
      · show E.powered q (σ (σ e.src))
        rw [hσ]; exact hp'
  unpowered c q hu := h.unpowered (σ c) q hu
  kinds q c hp := h.kinds q (σ c) hp

/-- Rule "타이밍" is invariant under relabelling cells by an involution. -/
theorem timing_map (hσ : ∀ c, σ (σ c) = c) {E : Electrical Cell Case} {T : Torches Cell}
    {J : Justification Cell} (h : TimingRules E T J) :
    TimingRules (elecMap σ E) (torchesMap σ T) (justMap σ J) :=
  ⟨fun e hf => h.1 (feedMap σ e) hf, fun t ht hg => by
    show J.stage (σ (σ (T.support (σ t)))) < J.stage (σ t)
    rw [hσ]; exact h.2 (σ t) ht hg⟩

/-- Support moves along a cell map that carries drivers, state sources and active edges. -/
theorem supported_map (hσ : ∀ c, σ (σ c) = c) {Edge Edge' : Type} {G : PowerGraph Cell Edge}
    {G' : PowerGraph Cell Edge'} {p : Cell → Prop}
    (hdrv : ∀ c, G.driver c → G'.driver (σ c))
    (hst : ∀ e, G.stateSource e → ∃ e', G'.stateSource e' ∧ G'.dst e' = σ (G.dst e))
    (hact : ∀ e, G.active e →
      ∃ e', G'.active e' ∧ G'.src e' = σ (G.src e) ∧ G'.dst e' = σ (G.dst e))
    {c : Cell} (h : Supported G p c) : Supported G' (fun x => p (σ x)) (σ c) := by
  induction h with
  | driver hd hp =>
    refine Supported.driver (hdrv _ hd) ?_
    show p (σ (σ _)); rw [hσ]; exact hp
  | state hs =>
    obtain ⟨e', h1, h2⟩ := hst _ hs
    rw [← h2]; exact Supported.state h1
  | step ha hp _ ih =>
    obtain ⟨e', h1, h2, h3⟩ := hact _ ha
    rw [← h3]
    refine Supported.step h1 ?_ ?_
    · rw [h2]; show p (σ (σ _)); rw [hσ]; exact hp
    · rw [h2]; exact ih

theorem founded_map (hσ : ∀ c, σ (σ c) = c) {Edge Edge' : Type} {G : PowerGraph Cell Edge}
    {G' : PowerGraph Cell Edge'} {p : Cell → Prop}
    (hdrv : ∀ c, G.driver c → G'.driver (σ c))
    (hst : ∀ e, G.stateSource e → ∃ e', G'.stateSource e' ∧ G'.dst e' = σ (G.dst e))
    (hact : ∀ e, G.active e →
      ∃ e', G'.active e' ∧ G'.src e' = σ (G.src e) ∧ G'.dst e' = σ (G.dst e))
    (h : Founded G p) : Founded G' (fun x => p (σ x)) := by
  intro x hx
  have := supported_map hσ hdrv hst hact (h (σ x) hx)
  rwa [hσ] at this

/-- **The lazy loop clauses are invariant**: foundedness in the strong power graph
(every region cut, `founded_iff_regionCut`) moves along an involution of cells. -/
theorem founded_strong_map (hσ : ∀ c, σ (σ c) = c) {E : Electrical Cell Case} {K : Kinds Cell}
    {T : Torches Cell} {q : Case} (h : Founded (strongGraph E K T) (E.powered q)) :
    Founded (strongGraph (elecMap σ E) (kindsMap σ K) (torchesMap σ T))
      ((elecMap σ E).powered q) := by
  refine founded_map (G := strongGraph E K T) hσ ?_ ?_ ?_ h
  · intro c hc
    show T.torch (σ (σ c)) ∨ K.switch (σ (σ c))
    rw [hσ]; exact hc
  · intro e he
    cases e with
    | plain e =>
      refine ⟨.plain (feedMap σ e), ⟨(elecMap_feeds hσ E e).2 he.1,
        (elecMap_isOpen hσ E e).2 he.2⟩, rfl⟩
    | strong d r =>
      refine ⟨.strong (feedMap σ d) (feedMap σ r), ⟨(elecMap_feeds hσ E r).2 he.1,
        (elecMap_isOpen hσ E r).2 he.2⟩, rfl⟩
  · intro e he
    cases e with
    | plain e =>
      exact ⟨.plain (feedMap σ e), ⟨(elecMap_feeds hσ E e).2 he.1, he.2⟩, rfl, rfl⟩
    | strong d r =>
      obtain ⟨h1, h2, h3, h4, h5, h6⟩ := he
      refine ⟨.strong (feedMap σ d) (feedMap σ r),
        ⟨(elecMap_feeds hσ E r).2 h1, h2, h3, (elecMap_feeds hσ E d).2 h4, h5, ?_⟩, rfl, rfl⟩
      show σ d.dst = σ r.src
      rw [h6]

end Transport

/-! ## Geometric layer: horizontal involutions of the block world -/

theorem beq_map {α β : Type} [DecidableEq α] [DecidableEq β] (f : α → β)
    (hf : ∀ a b, f a = f b → a = b) (a b : α) : (f a == f b) = (a == b) := by
  apply Bool.eq_iff_iff.2
  simp only [beq_iff_eq]
  exact ⟨hf a b, fun h => h ▸ rfl⟩

/-- A permutation `g` of the horizontal directions, extended to `Dir6` (up, down fixed). -/
def g6 (g : Dir4 → Dir4) : Dir6 → Dir6
  | .east => (g .east).toDir6
  | .west => (g .west).toDir6
  | .south => (g .south).toDir6
  | .north => (g .north).toDir6
  | .up => .up
  | .down => .down

/--
A horizontal involution of positions: `σ` swaps cells, `g` swaps horizontal
directions accordingly (`σ (p.step e) = (σ p).step (g6 g e)`), and `g` respects
opposite and perpendicular directions. The x, y and xy box mirrors are instances
(`mirrorX`, `mirrorY`, `mirrorXY`).
-/
structure HInv where
  g : Dir4 → Dir4
  g_g : ∀ d, g (g d) = d
  g_opp : ∀ d, g d.opposite = (g d).opposite
  perp_all : ∀ d (P : Dir4 → Bool), (g d).perp.all P = d.perp.all (fun e => P (g e))
  perp_mem : ∀ d p, p ∈ d.perp → g p ∈ (g d).perp
  σ : Pos → Pos
  σ_σ : ∀ p, σ (σ p) = p
  σ_step : ∀ p e, σ (p.step e) = (σ p).step (g6 g e)

namespace HInv

variable (H : HInv)

theorem g6_toDir6 (d : Dir4) : g6 H.g d.toDir6 = (H.g d).toDir6 := by cases d <;> rfl

theorem g6_g6_4 (d : Dir4) : g6 H.g (g6 H.g d.toDir6) = d.toDir6 := by
  rw [g6_toDir6, g6_toDir6, H.g_g]

theorem g6_g6 (e : Dir6) : g6 H.g (g6 H.g e) = e := by
  cases e
  · exact H.g6_g6_4 .east
  · exact H.g6_g6_4 .west
  · exact H.g6_g6_4 .south
  · exact H.g6_g6_4 .north
  · rfl
  · rfl

theorem g6_opp_4 (d : Dir4) : g6 H.g d.toDir6.opposite = (g6 H.g d.toDir6).opposite := by
  rw [← toDir6_opposite, g6_toDir6, g6_toDir6, H.g_opp, toDir6_opposite]

theorem g6_opp (e : Dir6) : g6 H.g e.opposite = (g6 H.g e).opposite := by
  cases e
  · exact H.g6_opp_4 .east
  · exact H.g6_opp_4 .west
  · exact H.g6_opp_4 .south
  · exact H.g6_opp_4 .north
  · rfl
  · rfl

theorem g_inj {a b : Dir4} (h : H.g a = H.g b) : a = b := by
  rw [← H.g_g a, h, H.g_g]

theorem g6_inj {a b : Dir6} (h : g6 H.g a = g6 H.g b) : a = b := by
  rw [← H.g6_g6 a, h, H.g6_g6]

theorem σ_inj {a b : Pos} (h : H.σ a = H.σ b) : a = b := by
  rw [← H.σ_σ a, h, H.σ_σ]

theorem σ_beq (a b : Pos) : (H.σ a == H.σ b) = (a == b) :=
  beq_map H.σ (fun _ _ h => H.σ_inj h) a b

theorem g_beq (a b : Dir4) : (H.g a == H.g b) = (a == b) :=
  beq_map H.g (fun _ _ h => H.g_inj h) a b

theorem g6_bne (a b : Dir6) : (g6 H.g a != g6 H.g b) = (a != b) := by
  show (!(g6 H.g a == g6 H.g b)) = !(a == b)
  rw [beq_map (g6 H.g) (fun _ _ h => H.g6_inj h) a b]

theorem g6_bne_up (a : Dir6) : (g6 H.g a != .up) = (a != .up) := H.g6_bne a .up

theorem step4_σ (p : Pos) (d : Dir4) : (H.σ p).step4 (H.g d) = H.σ (p.step4 d) := by
  simp only [Pos.step4, H.σ_step, g6_toDir6]

theorem step_σ (p : Pos) (e : Dir6) : (H.σ p).step (g6 H.g e) = H.σ (p.step e) :=
  (H.σ_step p e).symm

theorem stepUp_σ (p : Pos) : (H.σ p).step .up = H.σ (p.step .up) := H.step_σ p .up

theorem stepDown_σ (p : Pos) : (H.σ p).step .down = H.σ (p.step .down) := H.step_σ p .down

theorem any4 (P : Dir4 → Bool) : Dir4.all.any (fun d => P (H.g d)) = Dir4.all.any P := by
  apply Bool.eq_iff_iff.2
  simp only [List.any_eq_true]
  constructor
  · rintro ⟨d, -, h⟩; exact ⟨H.g d, mem_Dir4_all _, h⟩
  · rintro ⟨d, -, h⟩; exact ⟨H.g d, mem_Dir4_all _, by rw [H.g_g]; exact h⟩

theorem any6 (P : Dir6 → Bool) : Dir6.all.any (fun d => P (g6 H.g d)) = Dir6.all.any P := by
  apply Bool.eq_iff_iff.2
  simp only [List.any_eq_true]
  constructor
  · rintro ⟨d, -, h⟩; exact ⟨g6 H.g d, mem_Dir6_all _, h⟩
  · rintro ⟨d, -, h⟩; exact ⟨g6 H.g d, mem_Dir6_all _, by rw [H.g6_g6]; exact h⟩

/-! ### Attachments and blocks -/

def gA : Attach → Attach
  | .floor => .floor
  | .wall d => .wall (H.g d)

theorem gA_dir (a : Attach) : (H.gA a).dir = g6 H.g a.dir := by
  cases a with
  | floor => rfl
  | wall d => exact (H.g6_toDir6 d).symm

theorem gA_gA (a : Attach) : H.gA (H.gA a) = a := by
  cases a with
  | floor => rfl
  | wall d => simp only [gA, H.g_g]

theorem anyA (P : Attach → Bool) : Attach.all.any (fun a => P (H.gA a)) = Attach.all.any P := by
  apply Bool.eq_iff_iff.2
  simp only [List.any_eq_true]
  constructor
  · rintro ⟨a, -, h⟩; exact ⟨H.gA a, mem_Attach_all _, h⟩
  · rintro ⟨a, -, h⟩; exact ⟨H.gA a, mem_Attach_all _, by rw [H.gA_gA]; exact h⟩

def gB : Block → Block
  | .air => .air
  | .solid => .solid
  | .dust => .dust
  | .torch a => .torch (H.gA a)
  | .repeater d => .repeater (H.g d)
  | .switch a => .switch (H.gA a)

theorem gB_air : H.gB .air = .air := rfl
theorem gB_solid : H.gB .solid = .solid := rfl
theorem gB_dust : H.gB .dust = .dust := rfl
theorem gB_torch (a : Attach) : H.gB (.torch a) = .torch (H.gA a) := rfl
theorem gB_repeater (d : Dir4) : H.gB (.repeater d) = .repeater (H.g d) := rfl
theorem gB_switch (a : Attach) : H.gB (.switch a) = .switch (H.gA a) := rfl

theorem gB_gB (b : Block): H.gB (H.gB b) = b := by
  cases b <;> simp only [gB, H.gA_gA, H.g_g]

theorem gB_inj {a b : Block} (h : H.gB a = H.gB b) : a = b := by
  rw [← H.gB_gB a, h, H.gB_gB]

theorem gB_eq_iff (a b : Block) : H.gB a = b ↔ a = H.gB b :=
  ⟨fun h => by rw [← h, H.gB_gB], fun h => by rw [h, H.gB_gB]⟩

theorem gB_beq (a b : Block) : (H.gB a == H.gB b) = (a == b) :=
  beq_map H.gB (fun _ _ h => H.gB_inj h) a b

theorem gB_beq_repeater (b : Block) (d : Dir4) :
    (H.gB b == .repeater (H.g d)) = (b == .repeater d) :=
  H.gB_beq b (.repeater d)

theorem gB_beq_switch (b : Block) (a : Attach) : (H.gB b == .switch (H.gA a)) = (b == .switch a) :=
  H.gB_beq b (.switch a)

theorem isDust_gB (b : Block) : (H.gB b).isDust = b.isDust := by cases b <;> rfl
theorem isSolid_gB (b : Block) : (H.gB b).isSolid = b.isSolid := by cases b <;> rfl
theorem isTorch_gB (b : Block) : (H.gB b).isTorch = b.isTorch := by cases b <;> rfl
theorem sticks_gB (b : Block) : (H.gB b).sticks = b.sticks := by cases b <;> rfl

theorem repeaterOnAxis_gB (b : Block) (d : Dir4) :
    (H.gB b).repeaterOnAxis (H.g d) = b.repeaterOnAxis d := by
  cases b with
  | repeater e =>
    simp only [gB, Block.repeaterOnAxis]
    rw [← H.g_opp, H.g_beq, H.g_beq]
  | _ => rfl

/-! ### The mirrored world -/

/-- The mirror image of a world: the block at `p` is the turned block at `σ p`. -/
def img (w : World) : World := fun p => H.gB (w (H.σ p))

variable (w : World)

theorem img_σ (p : Pos) : H.img w (H.σ p) = H.gB (w p) := by
  simp only [img, H.σ_σ]

theorem img_img : H.img (H.img w) = w := by
  funext p; simp only [img, H.σ_σ, H.gB_gB]

theorem conn_img (c : Pos) (d : Dir4) : conn (H.img w) (H.σ c) (H.g d) = conn w c d := by
  simp only [conn, H.step4_σ, H.stepUp_σ, H.stepDown_σ, H.img_σ, H.isDust_gB, H.sticks_gB,
    H.repeaterOnAxis_gB, H.isSolid_gB]

theorem points_img (c : Pos) (d : Dir4) : points (H.img w) (H.σ c) (H.g d) = points w c d := by
  simp only [points, H.perp_all, H.conn_img, H.img_σ, H.isDust_gB]

theorem opp_g (d : Dir4) : (H.g d).opposite = H.g d.opposite := (H.g_opp d).symm

theorem toDir6_g (d : Dir4) : (H.g d).toDir6 = g6 H.g d.toDir6 := (H.g6_toDir6 d).symm

/-- rsdsl `Hard` commutes with the mirror. -/
theorem hard_img (c : Pos) : hard (H.img w) (H.σ c) = hard w c := by
  unfold hard
  conv => lhs; rw [← H.any4, ← H.anyA]
  simp only [H.img_σ, H.stepDown_σ, H.step4_σ, H.gA_dir, ← H.g6_opp, H.step_σ, H.isSolid_gB,
    H.isTorch_gB, H.gB_beq_repeater, H.gB_beq_switch]

/-- rsdsl `Strong` commutes with the mirror (power read through `σ`). -/
theorem strong_img (pw : Pos → Bool) (c : Pos) :
    strong (H.img w) (fun p => pw (H.σ p)) (H.σ c) = strong w pw c := by
  unfold strong
  conv => lhs; rw [← H.any4, ← H.anyA]
  simp only [H.img_σ, H.stepDown_σ, H.step4_σ, H.gA_dir, ← H.g6_opp, H.step_σ, H.isSolid_gB,
    H.isTorch_gB, H.gB_beq_repeater, H.gB_beq_switch, H.σ_σ]

/-- **The six rsdsl rules "전원 관계: …" commute with the mirror.** -/
theorem feeds_img (s t : Pos) (f : Source) (j : Sink) :
    feeds (H.img w) (H.σ s) (H.σ t) f j = feeds w s t f j := by
  cases f <;> cases j
  · -- dust → dust
    simp only [feeds]
    conv => lhs; rw [← H.any4]
    simp only [H.img_σ, H.isDust_gB, H.step4_σ, H.stepUp_σ, H.σ_beq, H.isSolid_gB]
  · -- dust → repeater
    simp only [feeds]
    conv => lhs; rw [← H.any4]
    simp only [H.img_σ, H.isDust_gB, H.step4_σ, H.σ_beq, H.opp_g, H.gB_beq_repeater]
  · -- dust → solid
    simp only [feeds]
    conv => lhs; rw [← H.any4]
    simp only [H.img_σ, H.isDust_gB, H.step4_σ, H.stepDown_σ, H.σ_beq, H.points_img,
      H.isSolid_gB]
  · -- torch → dust
    simp only [feeds]
    conv => lhs; rw [← H.any6]
    simp only [H.img_σ, H.isDust_gB, H.isTorch_gB, H.step_σ, H.σ_beq, H.g6_bne_up]
  · -- torch → repeater
    simp only [feeds]
    conv => lhs; rw [← H.any4]
    simp only [H.img_σ, H.isTorch_gB, H.step4_σ, H.σ_beq, H.opp_g, H.gB_beq_repeater]
  · -- torch → solid
    simp only [feeds, H.img_σ, H.isTorch_gB, H.isSolid_gB, H.stepUp_σ, H.σ_beq]
  · -- repeater → dust
    simp only [feeds, H.img_σ]
    cases w s <;> simp only [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]
    simp only [H.opp_g, H.step4_σ, H.σ_beq, H.isDust_gB]
  · -- repeater → repeater
    simp only [feeds, H.img_σ]
    cases w s <;> simp only [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]
    simp only [H.opp_g, H.step4_σ, H.σ_beq, H.gB_beq_repeater]
  · -- repeater → solid
    simp only [feeds, H.img_σ]
    cases w s <;> simp only [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]
    simp only [H.opp_g, H.step4_σ, H.σ_beq, H.isSolid_gB]
  · -- solid → dust
    simp only [feeds]
    conv => lhs; rw [← H.any6]
    simp only [H.hard_img, H.img_σ, H.isDust_gB, H.step_σ, H.σ_beq]
  · -- solid → repeater
    simp only [feeds]
    conv => lhs; rw [← H.any4]
    simp only [H.img_σ, H.isSolid_gB, H.step4_σ, H.σ_beq, H.opp_g, H.gB_beq_repeater]
  · rfl
  · -- switch → dust
    simp only [feeds, H.img_σ]
    cases w s <;> simp only [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]
    rename_i a
    conv => lhs; rw [← H.any6]
    simp only [H.gA_dir, H.g6_bne, H.step_σ, H.σ_beq, H.isDust_gB]
  · -- switch → repeater
    simp only [feeds, H.img_σ]
    cases w s <;> simp only [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]
    rename_i a
    conv => lhs; rw [← H.any4]
    simp only [H.gA_dir, H.toDir6_g, H.g6_bne, H.step4_σ, H.σ_beq, H.opp_g,
      H.gB_beq_repeater]
  · -- switch → solid
    simp only [feeds, H.img_σ]
    cases w s <;> simp only [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]
    simp only [H.gA_dir, H.step_σ, H.σ_beq]

/-- `feeds_img` at arbitrary positions. -/
theorem feeds_img' (s t : Pos) (f : Source) (j : Sink) :
    feeds (H.img w) s t f j = feeds w (H.σ s) (H.σ t) f j := by
  rw [← H.feeds_img w (H.σ s) (H.σ t), H.σ_σ, H.σ_σ]

theorem strong_img' (pw : Pos → Bool) (c : Pos) :
    strong (H.img w) (fun p => pw (H.σ p)) c = strong w pw (H.σ c) := by
  rw [← H.strong_img w pw (H.σ c), H.σ_σ]

/-! ### The Φ vocabulary of the mirrored world -/

theorem toElectrical_img {Case : Type} (pw : Case → Pos → Bool) :
    toElectrical (H.img w) (fun q c => pw q (H.σ c)) = elecMap H.σ (toElectrical w pw) := by
  simp only [toElectrical, elecMap, feedMap]
  congr 1
  · funext e; rw [H.feeds_img']
  · funext q c; rw [H.strong_img' w (pw q)]

theorem kindsOf_img : kindsOf (H.img w) = kindsMap H.σ (kindsOf w) := by
  simp only [kindsOf, kindsMap, img]
  congr 1 <;> funext c <;> apply propext <;> cases w (H.σ c) <;>
    simp [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]

theorem torchesOf_img : torchesOf (H.img w) = torchesMap H.σ (torchesOf w) := by
  simp only [torchesOf, torchesMap]
  congr 1
  · funext c; simp only [img, H.isTorch_gB]
  · funext t
    simp only [img]
    cases w (H.σ t) <;>
      simp only [H.gB_air, H.gB_solid, H.gB_dust, H.gB_torch, H.gB_repeater, H.gB_switch]
    all_goals first
      | exact (H.σ_σ t).symm
      | rw [H.σ_step, H.σ_σ, H.gA_dir]

theorem gB_eq_dust {b : Block} (h : H.gB b = .dust) : b = .dust := (H.gB_eq_iff _ _).1 h
theorem gB_eq_torch {b : Block} {a : Attach} (h : H.gB b = .torch a) : b = .torch (H.gA a) :=
  (H.gB_eq_iff _ _).1 h
theorem gB_eq_repeater {b : Block} {d : Dir4} (h : H.gB b = .repeater d) : b = .repeater (H.g d) :=
  (H.gB_eq_iff _ _).1 h
theorem gB_eq_switch {b : Block} {a : Attach} (h : H.gB b = .switch a) : b = .switch (H.gA a) :=
  (H.gB_eq_iff _ _).1 h

/-- The placement rules (`Support`) are mirror invariant. -/
theorem support_img (hS : Support w) : Support (H.img w) where
  dust c hc := by
    simp only [img, H.isSolid_gB, ← H.stepDown_σ]
    exact hS.dust _ (H.gB_eq_dust hc)
  repeater c d hc := by
    simp only [img, H.isSolid_gB, ← H.stepDown_σ]
    exact hS.repeater _ _ (H.gB_eq_repeater hc)
  torch c a hc := by
    simp only [img, H.isSolid_gB, H.σ_step, ← H.gA_dir]
    exact hS.torch _ _ (H.gB_eq_torch hc)
  switch c a hc := by
    simp only [img, H.isSolid_gB, H.σ_step, ← H.gA_dir]
    exact hS.switch _ _ (H.gB_eq_switch hc)

/-- The per-case dust clause of `lazy_dust_merge` is mirror invariant. -/
theorem dustCovered_img {Case : Type} {pw : Case → Pos → Bool} (h : DustCovered w pw) :
    DustCovered (H.img w) (fun q c => pw q (H.σ c)) := by
  intro q c hc hp
  obtain ⟨s, f, hf, hd⟩ := h q (H.σ c) (H.gB_eq_dust hc) hp
  refine ⟨H.σ s, f, ?_, ?_⟩
  · rw [H.feeds_img', H.σ_σ]; exact hf
  · show (if f = .solid then strong (H.img w) (fun c => pw q (H.σ c)) (H.σ s)
      else pw q (H.σ (H.σ s))) = true
    rw [H.strong_img, H.σ_σ]; exact hd

end HInv

/-! ### Two geometric bans of rsdsl, transcribed -/

/-- Rule "리피터가 다른 리피터 옆구리를 치면 잠김 → 금지": no repeater faces into the
side of another (a repeater at `c` facing `d` reads from `step(c, opposite(d))`). -/
def NoRepeaterLock (w : World) : Prop :=
  ∀ c d p, p ∈ d.perp → ¬ (w c = .repeater d ∧ w (c.step4 d.opposite) = .repeater p)

/-- Rule "스위치 옆 블록의 약전원은 토치는 무시하고 리피터는 받음 → 그런 배치 금지":
beside a lever (not on its attached side), no torch hangs on the neighbour cell, and a
solid neighbour has no repeater reading it. -/
def NoSwitchSide (w : World) : Prop :=
  ∀ c a d, w c = .switch a → d ≠ a.dir →
    (∀ b, w ((c.step d).step b.dir.opposite) ≠ .torch b) ∧
    (∀ e, ¬ (w (c.step d) = .solid ∧ w ((c.step d).step4 e) = .repeater e.opposite))

namespace HInv

variable (H : HInv) (w : World)

theorem noRepeaterLock_img (h : NoRepeaterLock w) : NoRepeaterLock (H.img w) := by
  rintro c d p hp ⟨h1, h2⟩
  apply h (H.σ c) (H.g d) (H.g p) (H.perp_mem d p hp)
  refine ⟨H.gB_eq_repeater h1, ?_⟩
  rw [← H.g_opp, H.step4_σ]
  exact H.gB_eq_repeater h2

theorem noSwitchSide_img (h : NoSwitchSide w) : NoSwitchSide (H.img w) := by
  intro c a d hc hd
  have hd' : g6 H.g d ≠ (H.gA a).dir := by
    rw [H.gA_dir]; exact fun h' => hd (H.g6_inj h')
  obtain ⟨h1, h2⟩ := h (H.σ c) (H.gA a) (g6 H.g d) (H.gB_eq_switch hc) hd'
  refine ⟨fun b hb => ?_, fun e ⟨he1, he2⟩ => ?_⟩
  · have := H.gB_eq_torch hb
    simp only [H.σ_step, H.g6_opp, ← H.gA_dir] at this
    exact h1 (H.gA b) this
  · apply h2 (H.g e)
    have he1' := (H.gB_eq_iff _ _).1 he1
    have he2' := H.gB_eq_repeater he2
    simp only [← H.step4_σ, H.σ_step] at he1' he2'
    rw [H.g_opp] at he2'
    exact ⟨he1', he2'⟩

/-! ### Kind assignments -/

/-- The mirror on rsdsl kinds; a lever keeps its input class. -/
def gK {Class : Type} : Kind Class → Kind Class
  | .air => .air
  | .solid => .solid
  | .dust => .dust
  | .torch a => .torch (H.gA a)
  | .repeater d => .repeater (H.g d)
  | .switch a k => .switch (H.gA a) k

/-- The mirrored Kind assignment. -/
def kmap {Class : Type} (κ : Pos → Kind Class) : Pos → Kind Class := fun p => H.gK (κ (H.σ p))

variable {Class : Type}

theorem gK_gK (k : Kind Class) : H.gK (H.gK k) = k := by
  cases k <;> simp only [gK, H.gA_gA, H.g_g]

theorem gK_eq_iff (a b : Kind Class) : H.gK a = b ↔ a = H.gK b :=
  ⟨fun h => by rw [← h, H.gK_gK], fun h => by rw [h, H.gK_gK]⟩

theorem kmap_kmap (κ : Pos → Kind Class) : H.kmap (H.kmap κ) = κ := by
  funext p; simp only [kmap, H.σ_σ, H.gK_gK]

theorem kmap_switch {κ : Pos → Kind Class} {c : Pos} {a : Attach} {k : Class} :
    H.kmap κ c = .switch a k ↔ κ (H.σ c) = .switch (H.gA a) k :=
  H.gK_eq_iff _ _

theorem decode_kmap (κ : Pos → Kind Class) : decode (H.kmap κ) = H.img (decode κ) := by
  funext p; simp only [decode, kmap, img]; cases κ (H.σ p) <;> rfl

end HInv

/-! ## The transcribed Φ of one instance, and its mirror image -/

/--
The public interface of an instance: the box (`inside`), the truth table of each class
(`on`), the input classes and their lever sites (`inSite c a k`: a lever of class `k`
may hang at `c` with attachment `a`), and per output the cells it may be observed at
and its class.
-/
structure Pins (Class Case Out : Type) where
  inside : Pos → Prop
  on : Class → Case → Bool
  input : Class → Prop
  inSite : Pos → Attach → Class → Prop
  outSite : Out → Pos → Prop
  outClass : Out → Class

/-- The instance seen in the mirror: box, lever sites and output sites mirrored. -/
def Pins.map {Class Case Out : Type} (H : HInv) (P : Pins Class Case Out) : Pins Class Case Out :=
  { P with
    inside := fun p => P.inside (H.σ p)
    inSite := fun c a k => P.inSite (H.σ c) (H.gA a) k
    outSite := fun o c => P.outSite o (H.σ c) }

/-- Which optional rule groups the configuration grounds. -/
structure Flags where
  /-- `timing`: rules "타이밍: …". -/
  timing : Bool
  /-- Lazy acyclicity (`rank_levels = 0` or merged dust): the loop clauses, i.e.
  foundedness in the strong power graph in every case. -/
  lazy : Bool
  /-- `lazy_dust_merge`: the per-case dust clause of rule "켜진 것은 켜진 원천이 있어야 함". -/
  dustCover : Bool

/--
**The Lean transcription of Φ for one instance.** `κ` is the rsdsl `Kind` assignment,
`pw` the per-case power `Powered[k, c]`, `J` the justification variables. Mode `m` and
order configuration `cfg` select default (`Mode.formula`) or merged dust
(`Mode.mergedDust`) and the rank/stage domains.
-/
structure PhiSol {Class Case Out : Type} (m : Mode) (cfg : OrderConfig) (fl : Flags)
    (P : Pins Class Case Out) (κ : Pos → Kind Class) (pw : Case → Pos → Bool)
    (J : Justification Pos) : Prop where
  /-- `@outside(Air)`: nothing outside the box. -/
  box : ∀ p, ¬ P.inside p → κ p = .air
  /-- Kind domain of `Repeater(d)`: input and output cell in the box (no `outward_ok`). -/
  repeaterBox : ∀ p d, κ p = .repeater d → P.inside (p.step4 d) ∧ P.inside (p.step4 d.opposite)
  support : Support (decode κ)
  noLock : NoRepeaterLock (decode κ)
  noSwitchSide : NoSwitchSide (decode κ)
  eager : EagerPhi m cfg (kindsOf (decode κ)) (torchesOf (decode κ)) (toElectrical (decode κ) pw) J
  /-- Rule "스위치는 자기 입력 신호만 실음". -/
  switch : ∀ q c a k, κ c = .switch a k → pw q c = P.on k q
  /-- Kind domain of `Switch(a, k)`: only at a lever site of class `k`. -/
  site : ∀ c a k, κ c = .switch a k → P.inSite c a k
  /-- Rule "입력마다 스위치는 정확히 하나": at least one … -/
  inputs : ∀ k, P.input k → ∃ c a, κ c = .switch a k
  /-- … and at most one. -/
  unique : ∀ c c' a a' k, κ c = .switch a k → κ c' = .switch a' k → c = c'
  /-- Rule "출력: 허용된 위치에서 관측": a cell of the site carries the output class. -/
  output : ∀ o, ∃ c, P.outSite o c ∧ ∀ q, pw q c = P.on (P.outClass o) q
  timing : fl.timing = true →
    TimingRules (toElectrical (decode κ) pw) (torchesOf (decode κ)) J
  lazy : fl.lazy = true → ∀ q,
    Founded (strongGraph (toElectrical (decode κ) pw) (kindsOf (decode κ)) (torchesOf (decode κ)))
      ((toElectrical (decode κ) pw).powered q)
  dustCovered : fl.dustCover = true → DustCovered (decode κ) pw

variable {Class Case Out : Type} {m : Mode} {cfg : OrderConfig} {fl : Flags}

/--
**Φ is closed under every horizontal involution, with the pins mapped.** A solution of
instance `P` mirrored by `H` (kinds turned, power and justification read through `σ`)
is a solution of the mirrored instance `P.map H`, in every mode and configuration.
-/
theorem PhiSol.map (H : HInv) {P : Pins Class Case Out} {κ : Pos → Kind Class}
    {pw : Case → Pos → Bool} {J : Justification Pos} (h : PhiSol m cfg fl P κ pw J) :
    PhiSol m cfg fl (P.map H) (H.kmap κ) (fun q c => pw q (H.σ c)) (justMap H.σ J) where
  box p hp := by
    show H.gK (κ (H.σ p)) = .air
    rw [h.box _ hp]; rfl
  repeaterBox p d hp := by
    have := h.repeaterBox (H.σ p) (H.g d) ((H.gK_eq_iff _ _).1 hp)
    show P.inside (H.σ (p.step4 d)) ∧ P.inside (H.σ (p.step4 d.opposite))
    rw [← H.step4_σ, ← H.step4_σ, H.g_opp]
    exact this
  support := by rw [H.decode_kmap]; exact H.support_img _ h.support
  noLock := by rw [H.decode_kmap]; exact H.noRepeaterLock_img _ h.noLock
  noSwitchSide := by rw [H.decode_kmap]; exact H.noSwitchSide_img _ h.noSwitchSide
  eager := by
    have := eagerPhi_map H.σ_σ h.eager
    rw [← H.toElectrical_img, ← H.kindsOf_img, ← H.torchesOf_img, ← H.decode_kmap] at this
    exact this
  switch q c a k hc := h.switch q (H.σ c) (H.gA a) k (H.kmap_switch.1 hc)
  site c a k hc := h.site (H.σ c) (H.gA a) k (H.kmap_switch.1 hc)
  inputs k hk := by
    obtain ⟨c, a, hc⟩ := h.inputs k hk
    refine ⟨H.σ c, H.gA a, H.kmap_switch.2 ?_⟩
    rw [H.σ_σ, H.gA_gA]; exact hc
  unique c c' a a' k hc hc' :=
    H.σ_inj (h.unique _ _ _ _ k (H.kmap_switch.1 hc) (H.kmap_switch.1 hc'))
  output o := by
    obtain ⟨c, hc, hq⟩ := h.output o
    refine ⟨H.σ c, ?_, fun q => ?_⟩
    · show P.outSite o (H.σ (H.σ c)); rw [H.σ_σ]; exact hc
    · show pw q (H.σ (H.σ c)) = _; rw [H.σ_σ]; exact hq q
  timing ht := by
    have := timing_map H.σ_σ (h.timing ht)
    rw [← H.toElectrical_img, ← H.torchesOf_img, ← H.decode_kmap] at this
    exact this
  lazy hl q := by
    have := founded_strong_map H.σ_σ (q := q) (h.lazy hl q)
    rw [← H.toElectrical_img, ← H.kindsOf_img, ← H.torchesOf_img, ← H.decode_kmap] at this
    exact this
  dustCovered hd := by
    rw [H.decode_kmap]; exact H.dustCovered_img _ (h.dustCovered hd)

/-- The Kind assignments Φ admits for an instance (the set `S` of the solver). -/
def PhiSet (m : Mode) (cfg : OrderConfig) (fl : Flags) (P : Pins Class Case Out)
    (κ : Pos → Kind Class) : Prop :=
  ∃ pw J, PhiSol m cfg fl P κ pw J

theorem phiSet_map (H : HInv) {P : Pins Class Case Out} {κ : Pos → Kind Class}
    (h : PhiSet m cfg fl P κ) : PhiSet m cfg fl (P.map H) (H.kmap κ) :=
  let ⟨_, _, hs⟩ := h
  ⟨_, _, hs.map H⟩

/-! ## The three box mirrors of `mirror_tuples` -/

/-- East and west swapped. -/
def gx : Dir4 → Dir4
  | .east => .west
  | .west => .east
  | .south => .south
  | .north => .north

/-- South and north swapped. -/
def gy : Dir4 → Dir4
  | .east => .east
  | .west => .west
  | .south => .north
  | .north => .south

/-- The x box mirror `x ↦ W - 1 - x` (`mirror_tuples` with `flip_x`). -/
def mirrorX (W : Nat) : HInv where
  g := gx
  g_g d := by cases d <;> rfl
  g_opp d := by cases d <;> rfl
  perp_all d P := by
    cases d <;> simp only [gx, Dir4.perp, List.all_cons, List.all_nil, Bool.and_true] <;>
      rw [Bool.and_comm]
  perp_mem d p hp := by
    cases d <;> cases p <;> simp_all [gx, Dir4.perp]
  σ p := ⟨(W : Int) - 1 - p.x, p.y, p.z⟩
  σ_σ p := by cases p; simp only [Pos.mk.injEq, and_true]; omega
  σ_step p e := by
    cases p; cases e <;> simp only [Pos.step, g6, gx, Dir4.toDir6, Pos.mk.injEq,
      and_true] <;> omega

/-- The y box mirror `y ↦ L - 1 - y` (`flip_y`). -/
def mirrorY (L : Nat) : HInv where
  g := gy
  g_g d := by cases d <;> rfl
  g_opp d := by cases d <;> rfl
  perp_all d P := by
    cases d <;> simp only [gy, Dir4.perp, List.all_cons, List.all_nil, Bool.and_true] <;>
      rw [Bool.and_comm]
  perp_mem d p hp := by
    cases d <;> cases p <;> simp_all [gy, Dir4.perp]
  σ p := ⟨p.x, (L : Int) - 1 - p.y, p.z⟩
  σ_σ p := by cases p; simp only [Pos.mk.injEq, and_true, true_and]; omega
  σ_step p e := by
    cases p; cases e <;> simp only [Pos.step, g6, gy, Dir4.toDir6, Pos.mk.injEq,
      and_true, true_and] <;> omega

/-- The xy box mirror (180° turn) `(x, y) ↦ (W - 1 - x, L - 1 - y)`. -/
def mirrorXY (W L : Nat) : HInv where
  g := Dir4.opposite
  g_g d := by cases d <;> rfl
  g_opp d := by cases d <;> rfl
  perp_all d P := by
    cases d <;> simp only [Dir4.opposite, Dir4.perp, List.all_cons, List.all_nil, Bool.and_true] <;>
      rw [Bool.and_comm]
  perp_mem d p hp := by
    cases d <;> cases p <;> simp_all [Dir4.opposite, Dir4.perp]
  σ p := ⟨(W : Int) - 1 - p.x, (L : Int) - 1 - p.y, p.z⟩
  σ_σ p := by cases p; simp only [Pos.mk.injEq, and_true]; omega
  σ_step p e := by
    cases p; cases e <;> simp only [Pos.step, g6, Dir4.opposite, Dir4.toDir6, Pos.mk.injEq,
      and_true, true_and] <;> omega

/-- The x box mirror of a world is the S3 `OptCert.mirrorWorld` (blocks turned by
`Mirror.fB`), so the Φ mirror and the S0/S3 mirror are the same map. -/
theorem mirrorX_gB (W : Nat) (b : Block) : (mirrorX W).gB b = Mirror.fB b := by
  cases b with
  | torch a => rcases a with _ | d <;> (try cases d) <;> rfl
  | repeater d => cases d <;> rfl
  | switch a => rcases a with _ | d <;> (try cases d) <;> rfl
  | _ => rfl

theorem mirrorX_img (W : Nat) (w : World) : (mirrorX W).img w = OptCert.mirrorWorld W w := by
  funext p
  show (mirrorX W).gB (w ((mirrorX W).σ p)) = Mirror.fB (w (OptCert.mbox W p))
  rw [mirrorX_gB]; rfl

/-! ## The free instance and the mirror rule -/

/-- The box `[0, W) × [0, L) × [0, H)`. -/
def boxIn (W L H : Nat) (p : Pos) : Prop :=
  0 ≤ p.x ∧ p.x < W ∧ 0 ≤ p.y ∧ p.y < L ∧ 0 ≤ p.z ∧ p.z < H

/-- `default_input_sites`: a cell on the horizontal boundary of the box. -/
def boundary (W L : Nat) (p : Pos) : Prop :=
  p.x = 0 ∨ p.y = 0 ∨ p.x = (W : Int) - 1 ∨ p.y = (L : Int) - 1

/--
The pins of a free instance (`dominance::free_instance`): every input class may put its
lever on any boundary cell with any attachment (`default_input_sites`, `TORCH_ATTACH`
is all five attachments), every output may be observed anywhere in the box, nothing is
fixed, given or blocked. (The Rust site list also drops attachments whose support cell
is outside the box; with `box` and `Support` such a lever is impossible anyway.)
-/
def freePins (W L H : Nat) (on : Class → Case → Bool) (input : Class → Prop)
    (outClass : Out → Class) : Pins Class Case Out where
  inside := boxIn W L H
  on := on
  input := input
  inSite c _ k := boxIn W L H c ∧ boundary W L c ∧ input k
  outSite _ c := boxIn W L H c
  outClass := outClass

section Free

variable (W L H : Nat) (on : Class → Case → Bool) (input : Class → Prop) (outClass : Out → Class)

theorem freePins_map_x : (freePins W L H on input outClass).map (mirrorX W) =
    freePins W L H on input outClass := by
  simp only [Pins.map, freePins, mirrorX]
  congr 1
  · funext p; apply propext; simp only [boxIn]; omega
  · funext c a k; apply propext; simp only [boxIn, boundary]
    exact ⟨fun ⟨h1, h2, h3⟩ => ⟨by omega, by omega, h3⟩, fun ⟨h1, h2, h3⟩ => ⟨by omega, by omega, h3⟩⟩
  · funext o c; apply propext; simp only [boxIn]; omega

theorem freePins_map_y : (freePins W L H on input outClass).map (mirrorY L) =
    freePins W L H on input outClass := by
  simp only [Pins.map, freePins, mirrorY]
  congr 1
  · funext p; apply propext; simp only [boxIn]; omega
  · funext c a k; apply propext; simp only [boxIn, boundary]
    exact ⟨fun ⟨h1, h2, h3⟩ => ⟨by omega, by omega, h3⟩, fun ⟨h1, h2, h3⟩ => ⟨by omega, by omega, h3⟩⟩
  · funext o c; apply propext; simp only [boxIn]; omega

theorem freePins_map_xy : (freePins W L H on input outClass).map (mirrorXY W L) =
    freePins W L H on input outClass := by
  simp only [Pins.map, freePins, mirrorXY]
  congr 1
  · funext p; apply propext; simp only [boxIn]; omega
  · funext c a k; apply propext; simp only [boxIn, boundary]
    exact ⟨fun ⟨h1, h2, h3⟩ => ⟨by omega, by omega, h3⟩, fun ⟨h1, h2, h3⟩ => ⟨by omega, by omega, h3⟩⟩
  · funext o c; apply propext; simp only [boxIn]; omega

/-- The x, y and xy box mirrors, as maps of Kind assignments (`mirror_tuples`). -/
def boxMirrors : List ((Pos → Kind Class) → Pos → Kind Class) :=
  [(mirrorX W).kmap, (mirrorY L).kmap, (mirrorXY W L).kmap]

/-- **The Lean Φ of a free instance is closed under the three box mirrors.** -/
theorem phiSet_closed (g : (Pos → Kind Class) → Pos → Kind Class) (hg : g ∈ boxMirrors W L)
    (κ : Pos → Kind Class) (h : PhiSet m cfg fl (freePins W L H on input outClass) κ) :
    PhiSet m cfg fl (freePins W L H on input outClass) (g κ) := by
  simp only [boxMirrors, List.mem_cons, List.not_mem_nil, or_false] at hg
  rcases hg with rfl | rfl | rfl
  · have := phiSet_map (mirrorX W) h; rwa [freePins_map_x] at this
  · have := phiSet_map (mirrorY L) h; rwa [freePins_map_y] at this
  · have := phiSet_map (mirrorXY W L) h; rwa [freePins_map_xy] at this

end Free

/-! ### Cost: non-air blocks in the box -/

/-- Weight of `max_blocks`/`optimize`: every non-air block, levers included. -/
def nonAir : Block → Nat
  | .air => 0
  | _ => 1

/-- The solver's cost: non-air blocks of the decoded world in the box. -/
def blocks (W L H : Nat) (κ : Pos → Kind Class) : Nat :=
  OptCert.boxCost nonAir W L H (decode κ)

theorem nonAir_gB (G : HInv) (b : Block) : nonAir (G.gB b) = nonAir b := by cases b <;> rfl

theorem rsum_reflect' (n : Nat) (g : Int → Nat) :
    OptCert.rsum n (fun i => g ((n : Int) - 1 - i)) = OptCert.rsum n (fun i => g i) := by
  rw [← OptCert.rsum_reflect n (fun i => g i)]
  apply OptCert.rsum_congr
  intro i hi
  congr 1
  omega

theorem boxCost_x (W L H : Nat) (w : World) :
    OptCert.boxCost nonAir W L H ((mirrorX W).img w) = OptCert.boxCost nonAir W L H w := by
  unfold OptCert.boxCost
  simp only [HInv.img, nonAir_gB]
  exact rsum_reflect' W (fun x => OptCert.rsum L fun y => OptCert.rsum H fun z => nonAir (w ⟨x, y, z⟩))

theorem boxCost_y (W L H : Nat) (w : World) :
    OptCert.boxCost nonAir W L H ((mirrorY L).img w) = OptCert.boxCost nonAir W L H w := by
  unfold OptCert.boxCost
  simp only [HInv.img, nonAir_gB]
  apply OptCert.rsum_congr
  intro x _
  exact rsum_reflect' L (fun y => OptCert.rsum H fun z => nonAir (w ⟨x, y, z⟩))

theorem boxCost_xy (W L H : Nat) (w : World) :
    OptCert.boxCost nonAir W L H ((mirrorXY W L).img w) = OptCert.boxCost nonAir W L H w := by
  unfold OptCert.boxCost
  simp only [HInv.img, nonAir_gB]
  rw [← rsum_reflect' W (fun x => OptCert.rsum L fun y => OptCert.rsum H fun z =>
    nonAir (w ⟨x, y, z⟩))]
  apply OptCert.rsum_congr
  intro x _
  exact rsum_reflect' L (fun y => OptCert.rsum H fun z => nonAir (w ⟨(W : Int) - 1 - x, y, z⟩))

/-- The box mirrors keep the block count. -/
theorem blocks_mirror (W L H : Nat) (g : (Pos → Kind Class) → Pos → Kind Class)
    (hg : g ∈ boxMirrors W L) (κ : Pos → Kind Class) : blocks W L H (g κ) = blocks W L H κ := by
  simp only [boxMirrors, List.mem_cons, List.not_mem_nil, or_false] at hg
  rcases hg with rfl | rfl | rfl <;> simp only [blocks, HInv.decode_kmap]
  · exact boxCost_x W L H _
  · exact boxCost_y W L H _
  · exact boxCost_xy W L H _

/--
**The mirror lex-leader rule keeps the optimum relative to the Lean Φ.** For a free
instance, any key `K` of Kind assignments, any sub-list `gs` of the three box mirrors
(the solver skips a mirror when the box is one cell wide) and any rule `R` implied by
"`K κ ≤ K (g κ)` for every `g ∈ gs`" (the solver compares torch positions only):
every Φ layout is matched by a Φ layout satisfying `R` with no more blocks. So adding
`R` changes neither the least block count nor any budget verdict (`OptPreserving.budget`),
in every mode and configuration `PhiSol` covers.
-/
theorem mirror_rule_preserving (W L H : Nat) (on : Class → Case → Bool) (input : Class → Prop)
    (outClass : Out → Class) (K : (Pos → Kind Class) → Nat)
    (gs : List ((Pos → Kind Class) → Pos → Kind Class)) (hgs : ∀ g ∈ gs, g ∈ boxMirrors W L)
    (R : (Pos → Kind Class) → Prop) (hR : ∀ κ, (∀ g ∈ gs, K κ ≤ K (g κ)) → R κ) :
    OptPreserving (PhiSet m cfg fl (freePins W L H on input outClass)) R (blocks W L H) :=
  lex_leader_partial K gs (fun g hg κ hκ => phiSet_closed W L H on input outClass g (hgs g hg) κ hκ)
    (fun g hg κ => Nat.le_of_eq (blocks_mirror W L H g (hgs g hg) κ)) R hR

/-- The budget form used by optimality proofs: with the mirror rule added, a budget is
feasible exactly when it is feasible in the Lean Φ alone. -/
theorem mirror_rule_budget (W L H : Nat) (on : Class → Case → Bool) (input : Class → Prop)
    (outClass : Out → Class) (K : (Pos → Kind Class) → Nat)
    (gs : List ((Pos → Kind Class) → Pos → Kind Class)) (hgs : ∀ g ∈ gs, g ∈ boxMirrors W L)
    (R : (Pos → Kind Class) → Prop) (hR : ∀ κ, (∀ g ∈ gs, K κ ≤ K (g κ)) → R κ) (k : Nat) :
    (∃ κ, PhiSet m cfg fl (freePins W L H on input outClass) κ ∧ blocks W L H κ ≤ k) ↔
    (∃ κ, (PhiSet m cfg fl (freePins W L H on input outClass) κ ∧ R κ) ∧ blocks W L H κ ≤ k) :=
  (mirror_rule_preserving W L H on input outClass K gs hgs R hR).budget k

end RedstoneFormal.Domain.PhiMirror
