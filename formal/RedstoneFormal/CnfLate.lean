import RedstoneFormal.CnfPhi
import RedstoneFormal.PhiBridge

/-!
# Track V-CNF3, part 1: the `Feeds` rule families hold for every default-mode `PhiSol`

`CnfPhi.lean` left `LateHold` (the three rule families that iterate `Feeds`: soundness,
justification, coverage) as a hypothesis of the end-to-end theorem. This file proves it.

* `mem_cells`: the dump's cell list is exactly the box.
* `eval_conn`, `eval_points`, `eval_hardF`, `eval_strongF`: the rsdsl `def`s evaluate, under
  the valuation `nuOf` of a layout, to the geometric `Physics.conn`/`points`,
  `Geo.hard`/`strong` of the decoded world.
* `contrib_sound`, `contrib_complete`: every entry of `feedContribs` whose formula holds is a
  geometric `Geo.feeds` relation, and every geometric relation between box cells has an
  entry whose formula holds.
* `feedTuples_eval`, `feedTuples_complete`: the grouped tuples (`feedTuples`) evaluate to
  exactly `Geo.feeds`, and every relation between box cells is a tuple.
* `late_hold`: `LateHold` for every `PhiSol` of `Mode.formula` (default mode) with the
  instance's order configuration and a vocabulary labelling (only the label and the
  constant-off part of `VocabCore` are read).
* `no_phi_layout_of_lrat_wf'`: the end-to-end theorem without `LateHold`.
-/

set_option linter.unusedSimpArgs false

namespace RedstoneFormal.CnfGround

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.PhiMirror

/-! ## The cell list -/

theorem mem_cells {I : Inst} {c : Pos} : c ∈ I.cells ↔ I.inside c = true := by
  obtain ⟨cx, cy, cz⟩ := c
  simp only [Inst.cells, List.mem_flatMap, List.mem_range, List.mem_map, Inst.inside,
    Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨z, hz, y, hy, x, hx, he⟩
    simp only [Pos.mk.injEq] at he
    omega
  · rintro ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩
    refine ⟨cz.toNat, by omega, cy.toNat, by omega, cx.toNat, by omega, ?_⟩
    simp only [Pos.mk.injEq]; omega

/-! ## Evaluating the vocabulary as the decoded world -/

section EvalWorld

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {sg : Pos → Option Nat} {J : Justification Pos}

theorem dec_box (hF : Fits I κ sg) {p : Pos} (hp : I.inside p = false) : decode κ p = .air := by
  simp [decode, hF.box p hp, decodeKind]

theorem dec_st (hF : Fits I κ sg) (p : Pos) (d : Dir6) : decode κ (I.st p d) = decode κ (p.step d) := by
  simp only [decode, kind_st hF]

/-- Outside the box a horizontal step stays outside after a vertical step. -/
theorem inside_vert_of_out {I : Inst} {c : Pos} (hc : I.inside c = true) (d : Dir4) (e : Dir6)
    (he : e = .up ∨ e = .down) (h : I.inside (c.step4 d) = false) :
    I.inside ((c.step4 d).step e) = false := by
  obtain ⟨x, y, z⟩ := c
  simp only [Inst.inside, Bool.and_eq_true, decide_eq_true_eq, Bool.and_eq_false_iff,
    decide_eq_false_iff_not] at hc h ⊢
  rcases he with rfl | rfl <;> cases d <;>
    simp only [Pos.step4, Pos.step, Dir4.toDir6] at h ⊢ <;> omega

theorem dec_st_vert (hF : Fits I κ sg) {c : Pos} (hc : I.inside c = true) (d : Dir4) (e : Dir6)
    (he : e = .up ∨ e = .down) :
    decode κ (I.st (I.st4 c d) e) = decode κ ((c.step4 d).step e) := by
  rw [dec_st hF]
  unfold Inst.st4 Inst.st
  split
  · rfl
  · rename_i h
    have h' : I.inside (c.step4 d) = false := by simpa [Pos.step4] using h
    rw [dec_box hF (inside_vert_of_out hc d e he h')]
    apply dec_box hF
    simp [Inst.inside, Inst.nowhere, Pos.step]
    rcases he with rfl | rfl <;> simp

theorem eval_kDust (hF : Fits I κ sg) (p : Pos) :
    (kindIs I p .dust).eval (nuOf I κ sg J) = (decode κ p).isDust := by
  rw [eval_kindIs hF]; simp only [decode]; cases κ p <;> rfl

theorem eval_kSolid (hF : Fits I κ sg) (p : Pos) :
    (kindIs I p .solid).eval (nuOf I κ sg J) = (decode κ p).isSolid := by
  rw [eval_kindIs hF]; simp only [decode]; cases κ p <;> rfl

theorem eval_kRep (hF : Fits I κ sg) (p : Pos) (d : Dir4) :
    (kindIs I p (.repeater d)).eval (nuOf I κ sg J) = (decode κ p == .repeater d) := by
  rw [eval_kindIs hF]; simp only [decode]; cases κ p <;> (apply Bool.eq_iff_iff.mpr; simp [kmOf, decodeKind, isSwitchA, Block.repeaterOnAxis])

theorem eval_kTorchAt (hF : Fits I κ sg) (p : Pos) (a : Attach) :
    (kindIs I p (.torch a)).eval (nuOf I κ sg J) = (decode κ p == .torch a) := by
  rw [eval_kindIs hF]; simp only [decode]; cases κ p <;> (apply Bool.eq_iff_iff.mpr; simp [kmOf, decodeKind, isSwitchA, Block.repeaterOnAxis])

theorem eval_kTorch (hF : Fits I κ sg) (p : Pos) :
    (kindAny I p isTorch).eval (nuOf I κ sg J) = (decode κ p).isTorch := by
  rw [eval_kindAny hF]; simp only [decode]; cases κ p <;> rfl

theorem eval_kSwitchA (hF : Fits I κ sg) (p : Pos) (a : Attach) :
    (kindAny I p (isSwitchA a)).eval (nuOf I κ sg J) = (decode κ p == .switch a) := by
  rw [eval_kindAny hF]; simp only [decode]; cases κ p <;> (apply Bool.eq_iff_iff.mpr; simp [kmOf, decodeKind, isSwitchA, Block.repeaterOnAxis])

theorem eval_stick (hF : Fits I κ sg) (p : Pos) :
    (stick I p).eval (nuOf I κ sg J) = (decode κ p).sticks := by
  unfold stick; rw [eval_kindAny hF]; simp only [decode]; cases κ p <;> rfl

theorem eval_kAxis (hF : Fits I κ sg) (p : Pos) (d : Dir4) :
    (kindAny I p (fun m => m == .repeater d || m == .repeater d.opposite)).eval (nuOf I κ sg J) =
      (decode κ p).repeaterOnAxis d := by
  rw [eval_kindAny hF]; simp only [decode]
  cases κ p <;> (apply Bool.eq_iff_iff.mpr; simp [kmOf, decodeKind, isSwitchA, Block.repeaterOnAxis])

theorem eval_conn (hF : Fits I κ sg) {c : Pos} (hc : I.inside c = true) (d : Dir4) :
    (conn I c d).eval (nuOf I κ sg J) = Physics.conn (decode κ) c d := by
  simp only [conn, RF.eval_named, RF.eval_and, RF.eval_or, RF.eval_not, List.all_cons,
    List.all_nil, List.any_cons, List.any_nil, eval_kDust hF, eval_stick hF, eval_kAxis hF,
    eval_kSolid hF]
  rw [dec_st_vert hF hc d .up (Or.inl rfl), dec_st_vert hF hc d .down (Or.inr rfl)]
  simp only [Inst.st4, dec_st hF, Physics.conn, Pos.step4, Bool.and_true, Bool.or_false,
    Bool.or_assoc]

theorem eval_points (hF : Fits I κ sg) {c : Pos} (hc : I.inside c = true) (d : Dir4) :
    (points I c d).eval (nuOf I κ sg J) = Physics.points (decode κ) c d := by
  simp only [points, RF.eval_named, RF.eval_and, RF.eval_or, RF.eval_not, List.all_cons,
    List.all_nil, List.any_cons, List.any_nil, eval_kDust hF, eval_conn hF hc, Physics.points,
    Bool.and_true, Bool.or_false, List.all_map, Function.comp_def]

theorem eval_hardF (hF : Fits I κ sg) (c : Pos) :
    (hardF I c).eval (nuOf I κ sg J) = Geo.hard (decode κ) c := by
  simp only [hardF, RF.eval_named, RF.eval_and, RF.eval_or, List.all_cons, List.all_nil,
    List.any_cons, List.any_nil, eval_kSolid hF, eval_kTorch hF, eval_kRep hF, eval_kSwitchA hF,
    List.any_map, Function.comp_def, Inst.st4, dec_st hF, Geo.hard, Pos.step4, Bool.and_true,
    Bool.or_false, Bool.or_assoc]

/-- `Powered[k, c]` is the layout's power in every case of the truth table. -/
theorem eval_poweredPw {pw : Nat → Pos → Bool}
    (hF : Fits I κ sg) (hl : ∀ q, q < I.cases → ∀ p, pw q p = pwOf I sg q p) {k : Nat}
    (hk : k < I.cases) (c : Pos) : (powered I k c).eval (nuOf I κ sg J) = pw k c := by
  rw [eval_powered hF, hl k hk]

theorem pw_st {pw : Nat → Pos → Bool}
    (hF : Fits I κ sg) (hl : ∀ q, q < I.cases → ∀ p, pw q p = pwOf I sg q p) {k : Nat}
    (hk : k < I.cases) (p : Pos) (d : Dir6) : pw k (I.st p d) = pw k (p.step d) := by
  rw [hl k hk, hl k hk, pwOf_st hF]

theorem eval_strongF {pw : Nat → Pos → Bool}
    (hF : Fits I κ sg) (hl : ∀ q, q < I.cases → ∀ p, pw q p = pwOf I sg q p) {k : Nat}
    (hk : k < I.cases) (c : Pos) :
    (strongF I k c).eval (nuOf I κ sg J) = Geo.strong (decode κ) (pw k) c := by
  simp only [strongF, RF.eval_and, RF.eval_or, List.all_cons, List.all_nil,
    List.any_cons, List.any_nil, eval_kSolid hF, eval_kTorch hF, eval_kRep hF, eval_kSwitchA hF,
    eval_poweredPw hF hl hk, List.any_map, Function.comp_def, Inst.st4, dec_st hF, Geo.strong,
    Pos.step4, Bool.and_true, Bool.or_false, Bool.or_assoc, pw_st hF hl hk]

end EvalWorld

/-! ## Entries of `feedContribs` are the geometric `Feeds` -/

section Contribs

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {sg : Pos → Option Nat} {J : Justification Pos}

theorem st_of_inside {p : Pos} {d : Dir6} (h : I.inside (I.st p d) = true) : I.st p d = p.step d := by
  unfold Inst.st at h ⊢; split
  · rfl
  · rename_i hn; simp [hn, inside_nowhere] at h

theorem st_of_inside_step {p : Pos} {d e : Dir6} (h : I.inside ((I.st p d).step e) = true) :
    I.st p d = p.step d := by
  unfold Inst.st at h ⊢; split
  · rfl
  · rename_i hn
    simp only [hn, ite_false] at h
    exfalso; revert h
    cases e <;> simp [Inst.inside, Inst.nowhere, Pos.step]

/-- The evaluation lemmas, as one simp set for the contribution formulas. -/
macro "feed_eval" hF:term:max hin:term:max : tactic => `(tactic|
  simp only [RF.eval_and, RF.eval_or, RF.eval_not, List.all_cons, List.all_nil, List.any_cons,
    List.any_nil, Bool.and_true, Bool.or_false, eval_kDust $hF, eval_kSolid $hF, eval_kRep $hF,
    eval_kTorch $hF, eval_hardF $hF, eval_points $hF $hin, eval_kindIs $hF, dec_st $hF,
    Bool.and_eq_true, Bool.not_eq_true'] at *)

theorem contrib_sound (hF : Fits I κ sg) :
    ∀ x ∈ feedContribs I, I.inside x.1.1 = true → I.inside x.1.2.1 = true →
      x.2.eval (nuOf I κ sg J) = true →
      Geo.feeds (decode κ) x.1.1 x.1.2.1 x.1.2.2.1 x.1.2.2.2 = true := by
  rintro ⟨⟨s, t, f, j⟩, r⟩ hx hs ht hr
  dsimp only at hs ht hr ⊢
  obtain ⟨c, hc, hx⟩ := List.mem_flatMap.mp hx
  have hin := mem_cells.mp hc
  simp only [List.mem_append, List.mem_flatMap, List.mem_cons, List.mem_singleton,
    List.not_mem_nil, or_false, Prod.mk.injEq, List.mem_map, List.mem_filter] at hx
  rcases hx with (((((((⟨a, -, h | h | h⟩ | h) | ⟨a, -, h | h⟩) | ⟨a, -, h | h⟩) |
    ⟨a, -, h | h | h⟩) | ⟨a, -, h⟩) | ⟨a, -, h⟩) | ⟨⟨c', a, k⟩, ⟨-, hcc⟩, h⟩)
  · -- flat dust
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [Geo.feeds, hr, Bool.true_and, List.any_eq_true, Bool.or_eq_true, beq_iff_eq]
    exact ⟨a, mem_Dir4_all a, Or.inl (Or.inl rfl)⟩
  · -- stair up
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    have h2 := ht; rw [st_of_inside ht] at h2
    rw [st_of_inside ht] at hr ⊢
    rw [st_of_inside_step h2] at hr ⊢
    feed_eval hF hin
    simp only [Geo.feeds, hr, Bool.true_and, List.any_eq_true, Bool.or_eq_true, beq_iff_eq,
      Bool.and_eq_true, Bool.not_eq_true']
    exact ⟨a, mem_Dir4_all a, Or.inl (Or.inr ⟨rfl, trivial⟩)⟩
  · -- stair down
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at hs hr ⊢
    have h2 := hs; rw [st_of_inside hs] at h2
    rw [st_of_inside hs] at hr ⊢
    rw [st_of_inside_step h2] at hr ⊢
    feed_eval hF hin
    simp only [Geo.feeds, hr, Bool.true_and, List.any_eq_true, Bool.or_eq_true, beq_iff_eq,
      Bool.and_eq_true, Bool.not_eq_true']
    exact ⟨a, mem_Dir4_all a, Or.inr ⟨rfl, trivial⟩⟩
  · -- dust → block below
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    rw [st_of_inside ht]
    feed_eval hF hin
    simp [Geo.feeds, hr]
  · -- dust → pointed block
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [Geo.feeds, Bool.and_eq_true, List.any_eq_true, Bool.or_eq_true, beq_iff_eq]
    refine ⟨?_, Or.inr ⟨a, mem_Dir4_all a, ⟨⟨rfl, hr.1⟩, hr.2⟩⟩⟩
    have := hr.1; simp only [Physics.points, Bool.and_eq_true] at this; exact this.1
  · -- dust → repeater
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [Geo.feeds, Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hr ⊢
    exact ⟨hr.1, a, mem_Dir4_all a, rfl, hr.2⟩
  · -- torch → up block / dust
    cases a <;> simp at h <;> obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h <;>
      rw [st_of_inside ht] <;> feed_eval hF hin <;> simp [Geo.feeds, hr, Dir6.all]
  · -- torch → repeater
    cases a <;> simp at h <;> obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h <;>
      rw [st_of_inside ht] <;> feed_eval hF hin <;>
      simp [Geo.feeds, hr, Dir4.all, Pos.step4, Dir4.toDir6]
  · -- repeater → block
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [beq_iff_eq] at hr
    simp [Geo.feeds, hr, Pos.step4]
  · -- repeater → dust
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [beq_iff_eq] at hr
    simp [Geo.feeds, hr, Pos.step4]
  · -- repeater → repeater
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [beq_iff_eq] at hr
    simp [Geo.feeds, hr, Pos.step4]
  · -- block → repeater
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    simp only [Inst.st4] at ht hr ⊢
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [Geo.feeds, Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hr ⊢
    exact ⟨hr.1, a, mem_Dir4_all a, rfl, hr.2⟩
  · -- hard block → dust
    obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h
    rw [st_of_inside ht] at hr ⊢
    feed_eval hF hin
    simp only [Geo.feeds, Bool.and_eq_true, List.any_eq_true, beq_iff_eq] at hr ⊢
    exact ⟨⟨hr.1, hr.2⟩, a, mem_Dir6_all a, rfl⟩
  · -- lever
    dsimp only at h
    have hsw : ∀ {p : Pos}, (kindIs I p (KM.switch a k)).eval (nuOf I κ sg J) = true →
        decode κ p = .switch a := by
      intro p hp
      rw [eval_kindIs hF] at hp
      simp only [beq_iff_eq, kmOf_eq_switch_iff] at hp
      simp [decode, hp, decodeKind]
    rcases h with ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ | ⟨e, -, h⟩
    · rw [st_of_inside ht]
      simp [Geo.feeds, hsw hr]
    · by_cases he : e = a.dir
      · subst he; simp at h
      · simp only [beq_iff_eq, he, ite_false, List.mem_append, List.mem_singleton,
          Prod.mk.injEq] at h
        rcases h with ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ | h
        · rw [st_of_inside ht] at hr ⊢
          simp only [RF.eval_and, List.all_cons, List.all_nil, Bool.and_true,
            Bool.and_eq_true] at hr
          have hd := hr.2
          rw [eval_kDust hF] at hd
          simp only [Geo.feeds, hsw hr.1, hd, Bool.true_and, List.any_eq_true, Bool.and_eq_true,
            bne_iff_ne, ne_eq, beq_iff_eq]
          exact ⟨e, mem_Dir6_all e, he, rfl⟩
        · cases e <;> simp at h <;> obtain ⟨⟨rfl, rfl, rfl, rfl⟩, rfl⟩ := h <;>
            rw [st_of_inside ht] at hr ⊢ <;>
            simp only [RF.eval_and, List.all_cons, List.all_nil, Bool.and_true,
              Bool.and_eq_true] at hr <;>
            have hd := hr.2 <;> rw [eval_kRep hF] at hd <;>
            simp only [beq_iff_eq] at hd <;>
            simp_all [Geo.feeds, hsw hr.1, Dir4.all, Pos.step4, Dir4.toDir6]

/-! ### Membership of the entries -/

theorem cellContrib_mem {c : Pos} (hc : c ∈ I.cells) {x : (Pos × Pos × Source × Sink) × RF}
    (h : x ∈ (Dir4.all.flatMap fun d =>
      let up := I.st (I.st4 c d) .up
      let stair := RF.and [kindIs I c .dust, kindIs I up .dust, .not (kindIs I (I.st c .up) .solid)]
      [((c, I.st4 c d, .dust, .dust), .and [kindIs I c .dust, kindIs I (I.st4 c d) .dust]),
       ((c, up, .dust, .dust), stair),
       ((up, c, .dust, .dust), stair)]) ++
    [((c, I.st c .down, .dust, .solid), kindIs I c .dust)] ++
    (Dir4.all.flatMap fun d =>
      [((c, I.st4 c d, .dust, .solid), .and [points I c d, kindIs I (I.st4 c d) .solid]),
       ((c, I.st4 c d, .dust, .repeater),
         .and [kindIs I c .dust, kindIs I (I.st4 c d) (.repeater d.opposite)])]) ++
    (Dir6.all.flatMap fun d =>
      (if d == .up then [((c, I.st c d, .torch, .solid),
          RF.and [kindAny I c isTorch, kindIs I (I.st c d) .solid])]
       else [((c, I.st c d, .torch, .dust), .and [kindAny I c isTorch, kindIs I (I.st c d) .dust])]) ++
      (match d with
       | .east | .west | .north | .south =>
         let d4 : Dir4 := match d with
           | .east => .east | .west => .west | .north => .north | _ => .south
         [((c, I.st c d, .torch, .repeater),
           .and [kindAny I c isTorch, kindIs I (I.st c d) (.repeater d4.opposite)])]
       | _ => [])) ++
    (Dir4.all.flatMap fun d =>
      let out := I.st4 c d.opposite
      [((c, out, .repeater, .solid), .and [kindIs I c (.repeater d), kindIs I out .solid]),
       ((c, out, .repeater, .dust), .and [kindIs I c (.repeater d), kindIs I out .dust]),
       ((c, out, .repeater, .repeater), .and [kindIs I c (.repeater d), kindIs I out (.repeater d)])]) ++
    (Dir4.all.map fun d =>
      ((c, I.st4 c d, .solid, .repeater), RF.and [kindIs I c .solid, kindIs I (I.st4 c d) (.repeater d.opposite)])) ++
    (Dir6.all.map fun d => ((c, I.st c d, .solid, .dust), RF.and [hardF I c, kindIs I (I.st c d) .dust])) ++
    (I.switchSite.filter (fun (c', _, _) => c' == c) |>.flatMap fun (_, a, k) =>
      let sw := kindIs I c (.switch a k)
      [((c, I.st c a.dir, .switch, .solid), sw)] ++
      (Dir6.all.flatMap fun d => if d == a.dir then [] else
        let t := I.st c d
        [((c, t, .switch, .dust), RF.and [sw, kindIs I t .dust])] ++
        (match d with
         | .east | .west | .north | .south =>
           let d4 : Dir4 := match d with
             | .east => .east | .west => .west | .north => .north | _ => .south
           [((c, t, .switch, .repeater), RF.and [sw, kindIs I t (.repeater d4.opposite)])]
         | _ => [])))) :
    x ∈ feedContribs I :=
  List.mem_flatMap.mpr ⟨c, hc, h⟩

theorem st_eq_step {p : Pos} {d : Dir6} (h : I.inside (p.step d) = true) : I.st p d = p.step d := by
  unfold Inst.st; simp [h]

theorem inside_step4_of_vert {c : Pos} (hc : I.inside c = true) (d : Dir4) {e : Dir6}
    (he : e = .up ∨ e = .down) (h : I.inside ((c.step4 d).step e) = true) :
    I.inside (c.step4 d) = true := by
  cases h' : I.inside (c.step4 d)
  · rw [inside_vert_of_out hc d e he h'] at h; cases h
  · rfl

theorem dec_switch {p : Pos} {a : Attach} (h : decode κ p = .switch a) : ∃ k, κ p = .switch a k := by
  simp only [decode] at h
  revert h; cases κ p <;> simp [decodeKind]


/-- Every geometric relation between box cells has an entry whose formula holds. -/
theorem contrib_complete (hF : Fits I κ sg)
    (hsite : ∀ c a k, κ c = .switch a k → I.isSwitchSite c a k = true)
    {s t : Pos} {f : Source} {j : Sink} (hs : I.inside s = true) (ht : I.inside t = true)
    (h : Geo.feeds (decode κ) s t f j = true) :
    ∃ r, ((s, t, f, j), r) ∈ feedContribs I ∧ r.eval (nuOf I κ sg J) = true := by
  have hsc := mem_cells.mpr hs
  have htc := mem_cells.mpr ht
  cases f <;> cases j <;> simp only [Geo.feeds, Bool.and_eq_true, List.any_eq_true,
    Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at h
  · -- dust → dust
    obtain ⟨⟨h1, h2⟩, d, -, (e | ⟨e, hup⟩) | ⟨e, hup⟩⟩ := h
    · subst e
      have e : I.st4 s d = s.step4 d := st_eq_step ht
      rw [← e]
      refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_self ..⟩)))))))), ?_⟩
      feed_eval hF hs
      simp [e, h1, h2]
    · subst e
      have h4 : I.inside (s.step d.toDir6) = true := inside_step4_of_vert hs d (Or.inl rfl) ht
      have ht' : I.inside ((s.step d.toDir6).step .up) = true := ht
      have hu : I.st (I.st4 s d) .up = (s.step4 d).step .up := by
        rw [Inst.st4, st_eq_step h4, st_eq_step ht']; rfl
      have he4 : I.st4 s d = s.step4 d := st_eq_step h4
      rw [← hu]
      refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_of_mem _ (List.mem_cons_self ..)⟩)))))))), ?_⟩
      feed_eval hF hs
      simp [hu, he4, h1, h2, hup]
    · subst e
      have h4 : I.inside (t.step d.toDir6) = true := inside_step4_of_vert ht d (Or.inl rfl) hs
      have hs' : I.inside ((t.step d.toDir6).step .up) = true := hs
      have hu : I.st (I.st4 t d) .up = (t.step4 d).step .up := by
        rw [Inst.st4, st_eq_step h4, st_eq_step hs']; rfl
      have he4 : I.st4 t d = t.step4 d := st_eq_step h4
      rw [← hu]
      refine ⟨_, cellContrib_mem htc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))⟩)))))))), ?_⟩
      feed_eval hF ht
      simp [hu, he4, h1, h2, hup]
  · -- dust → repeater
    obtain ⟨h1, d, -, e, h2⟩ := h
    subst e
    have e : I.st4 s d = s.step4 d := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_of_mem _ (List.mem_cons_self ..)⟩))))))), ?_⟩
    feed_eval hF hs
    simp [e, h1, h2]
  · -- dust → block
    obtain ⟨h1, e | ⟨d, -, ⟨e, hp⟩, h2⟩⟩ := h
    · subst e
      have e : I.st s .down = s.step .down := st_eq_step ht
      rw [← e]
      refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_cons_self ..)))))))), ?_⟩
      feed_eval hF hs
      exact h1
    · subst e
      have e : I.st4 s d = s.step4 d := st_eq_step ht
      rw [← e]
      refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_self ..⟩))))))), ?_⟩
      feed_eval hF hs
      simp [e, hp, h2]
  · -- torch → dust
    obtain ⟨⟨h1, h2⟩, d, -, hd, e⟩ := h
    subst e
    have e : I.st s d = s.step d := st_eq_step ht
    rw [← e]
    have hd' : (d == Dir6.up) = false := by simpa using hd
    refine ⟨RF.and [kindAny I s isTorch, kindIs I (I.st s d) .dust],
      cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨d, mem_Dir6_all _, List.mem_append_left _ (by simp only [hd', Bool.false_eq_true, ite_false]; exact List.mem_cons_self ..)⟩)))))), ?_⟩
    feed_eval hF hs
    simp [e, h1, h2]
  · -- torch → repeater
    obtain ⟨h1, d, -, e, h2⟩ := h
    subst e
    have e : I.st s d.toDir6 = s.step d.toDir6 := st_eq_step ht
    simp only [Pos.step4] at h2 ⊢
    rw [← e]
    refine ⟨RF.and [kindAny I s isTorch, kindIs I (I.st s d.toDir6) (.repeater d.opposite)],
      cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨d.toDir6, mem_Dir6_all _, List.mem_append_right _ (by cases d <;> exact List.mem_cons_self ..)⟩)))))), ?_⟩
    feed_eval hF hs
    simp [e, h1, h2]
  · -- torch → block above
    obtain ⟨⟨h1, e⟩, h2⟩ := h
    subst e
    have e : I.st s .up = s.step .up := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨.up, mem_Dir6_all _, List.mem_append_left _ (List.mem_cons_self ..)⟩)))))), ?_⟩
    feed_eval hF hs
    simp [e, h1, h2]
  · -- repeater → dust
    generalize hw : decode κ s = b at h
    cases b
    all_goals try (simp at h; done)
    rename_i d
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨e, h2⟩ := h
    subst e
    have e : I.st4 s d.opposite = s.step4 d.opposite := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_of_mem _ (List.mem_cons_self ..)⟩))))), ?_⟩
    feed_eval hF hs
    simp [e, hw, h2]
  · -- repeater → repeater
    generalize hw : decode κ s = b at h
    cases b
    all_goals try (simp at h; done)
    rename_i d
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨e, h2⟩ := h
    subst e
    have e : I.st4 s d.opposite = s.step4 d.opposite := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))⟩))))), ?_⟩
    feed_eval hF hs
    simp [e, hw, h2]
  · -- repeater → solid
    generalize hw : decode κ s = b at h
    cases b
    all_goals try (simp at h; done)
    rename_i d
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨e, h2⟩ := h
    subst e
    have e : I.st4 s d.opposite = s.step4 d.opposite := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.mpr ⟨d, mem_Dir4_all d, List.mem_cons_self ..⟩))))), ?_⟩
    feed_eval hF hs
    simp [e, hw, h2]
  · -- hard block → dust
    obtain ⟨⟨h1, h2⟩, d, -, e⟩ := h
    subst e
    have e : I.st s d = s.step d := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨d, mem_Dir6_all d, rfl⟩))), ?_⟩
    feed_eval hF hs
    simp [e, h1, h2]
  · -- block → repeater
    obtain ⟨h1, d, -, e, h2⟩ := h
    subst e
    have e : I.st4 s d = s.step4 d := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨d, mem_Dir4_all d, rfl⟩)))), ?_⟩
    feed_eval hF hs
    simp [e, h1, h2]
  · exact absurd h (by simp)
  · -- lever → dust
    generalize hw : decode κ s = b at h
    cases b
    all_goals try (simp at h; done)
    rename_i a
    obtain ⟨k, hk⟩ := dec_switch hw
    have hm := isSwitchSite_mem (hsite s a k hk)
    simp only [Bool.and_eq_true, List.any_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at h
    obtain ⟨h2, d, -, hd, e⟩ := h
    subst e
    have e : I.st s d = s.step d := st_eq_step ht
    rw [← e]
    have hd' : (d == a.dir) = false := by simpa using hd
    refine ⟨RF.and [kindIs I s (.switch a k), kindIs I (I.st s d) .dust], cellContrib_mem hsc (List.mem_append_right _ (List.mem_flatMap.mpr ⟨(s, a, k), List.mem_filter.mpr ⟨hm, by simp⟩, List.mem_append_right _ (List.mem_flatMap.mpr ⟨d, mem_Dir6_all d, by simp only [hd', Bool.false_eq_true, ite_false]; exact List.mem_append_left _ (List.mem_cons_self ..)⟩)⟩)), ?_⟩
    feed_eval hF hs
    simp [e, hk, h2]
  · -- lever → repeater
    generalize hw : decode κ s = b at h
    cases b
    all_goals try (simp at h; done)
    rename_i a
    obtain ⟨k, hk⟩ := dec_switch hw
    have hm := isSwitchSite_mem (hsite s a k hk)
    simp only [Bool.and_eq_true, List.any_eq_true, bne_iff_ne, ne_eq, beq_iff_eq] at h
    obtain ⟨d, -, ⟨hd, e⟩, h2⟩ := h
    subst e
    have e : I.st s d.toDir6 = s.step d.toDir6 := st_eq_step ht
    simp only [Pos.step4] at h2 ⊢
    rw [← e]
    have hd' : (d.toDir6 == a.dir) = false := by simpa using hd
    refine ⟨RF.and [kindIs I s (.switch a k), kindIs I (I.st s d.toDir6) (.repeater d.opposite)], cellContrib_mem hsc (List.mem_append_right _ (List.mem_flatMap.mpr ⟨(s, a, k), List.mem_filter.mpr ⟨hm, by simp⟩, List.mem_append_right _ (List.mem_flatMap.mpr ⟨d.toDir6, mem_Dir6_all _, by simp only [hd', Bool.false_eq_true, ite_false]; exact List.mem_append_right _ (by cases d <;> exact List.mem_cons_self ..)⟩)⟩)), ?_⟩
    feed_eval hF hs
    simp [e, hk, h2]
  · -- lever → solid
    generalize hw : decode κ s = b at h
    cases b
    all_goals try (simp at h; done)
    rename_i a
    obtain ⟨k, hk⟩ := dec_switch hw
    have hm := isSwitchSite_mem (hsite s a k hk)
    simp only [beq_iff_eq] at h
    subst h
    have e : I.st s a.dir = s.step a.dir := st_eq_step ht
    rw [← e]
    refine ⟨_, cellContrib_mem hsc (List.mem_append_right _ (List.mem_flatMap.mpr ⟨(s, a, k), List.mem_filter.mpr ⟨hm, by simp⟩, List.mem_append_left _ (List.mem_cons_self ..)⟩)), ?_⟩
    rw [eval_kindIs hF]
    simp [hk]

end Contribs

/-! ## The grouped tuples are exactly the geometric `Feeds` -/

section Tuples

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {sg : Pos → Option Nat} {J : Justification Pos}

theorem mem_feedTuples {x : (Pos × Pos × Source × Sink) × RF} (hx : x ∈ feedTuples I) :
    I.inside x.1.1 = true ∧ I.inside x.1.2.1 = true ∧
      ∀ ν : Atom → Bool, x.2.eval ν = true ↔
        ∃ r, (x.1, r) ∈ feedContribs I ∧ r.eval ν = true := by
  simp only [feedTuples, List.mem_map, List.mem_eraseDups] at hx
  obtain ⟨key, ⟨y, hy, rfl⟩, rfl⟩ := hx
  have hy' := List.mem_filter.mp hy
  simp only [Bool.and_eq_true] at hy'
  refine ⟨hy'.2.1, hy'.2.2, fun ν => ?_⟩
  simp only [RF.eval_named, RF.eval_or, List.any_eq_true, List.mem_map, List.mem_filter,
    decide_eq_true_eq]
  constructor
  · rintro ⟨r, ⟨z, ⟨hz, hzk⟩, rfl⟩, hr⟩
    refine ⟨z.2, ?_, hr⟩
    rw [← hzk]; exact hz.1
  · rintro ⟨r, hr, hev⟩
    refine ⟨r, ⟨(y.1, r), ⟨⟨hr, ?_⟩, rfl⟩, rfl⟩, hev⟩
    simp only [Bool.and_eq_true]; exact hy'.2

/-- **A grouped tuple's formula is the geometric relation.** -/
theorem feedTuples_eval (hF : Fits I κ sg)
    (hsite : ∀ c a k, κ c = .switch a k → I.isSwitchSite c a k = true)
    {x : (Pos × Pos × Source × Sink) × RF} (hx : x ∈ feedTuples I) :
    I.inside x.1.1 = true ∧ I.inside x.1.2.1 = true ∧
      x.2.eval (nuOf I κ sg J) = Geo.feeds (decode κ) x.1.1 x.1.2.1 x.1.2.2.1 x.1.2.2.2 := by
  obtain ⟨hs, ht, hev⟩ := mem_feedTuples hx
  refine ⟨hs, ht, ?_⟩
  apply Bool.eq_iff_iff.mpr
  rw [hev]
  constructor
  · rintro ⟨r, hr, hre⟩
    exact contrib_sound hF (x.1, r) hr hs ht hre
  · intro h
    exact contrib_complete hF hsite hs ht h

/-- **Every geometric relation between box cells is a grouped tuple.** -/
theorem feedTuples_complete (hF : Fits I κ sg)
    (hsite : ∀ c a k, κ c = .switch a k → I.isSwitchSite c a k = true)
    {s t : Pos} {f : Source} {j : Sink} (hs : I.inside s = true) (ht : I.inside t = true)
    (h : Geo.feeds (decode κ) s t f j = true) : ∃ R, ((s, t, f, j), R) ∈ feedTuples I := by
  obtain ⟨r, hr, -⟩ := contrib_complete (J := ⟨fun _ => False, fun _ => 0, fun _ => 0, fun _ => False,
    fun _ => False⟩) hF hsite hs ht h
  refine ⟨_, List.mem_map.mpr ⟨(s, t, f, j), ?_, rfl⟩⟩
  rw [List.mem_eraseDups]
  exact List.mem_map.mpr ⟨_, List.mem_filter.mpr ⟨hr, by simp [hs, ht]⟩, rfl⟩

end Tuples

/-! ## The `Feeds` families hold -/

section Late

variable {I : Inst} {κ : Pos → Geo.Kind Nat} {sg : Pos → Option Nat} {J : Justification Pos}
  {pw : Nat → Pos → Bool} {fl : Flags}

theorem feeds_src_ne_air {w : World} {s t : Pos} {f : Source} {j : Sink}
    (h : Geo.feeds w s t f j = true) : w s ≠ .air := by
  intro hw
  cases f <;> cases j <;>
    simp [Geo.feeds, hw, Geo.hard, Block.isDust, Block.isSolid, Block.isTorch] at h

theorem inside_of_ne_air (hF : Fits I κ sg) {p : Pos} (h : decode κ p ≠ .air) : I.inside p = true := by
  cases e : I.inside p
  · exact absurd (dec_box hF e) h
  · rfl

theorem eval_wire (hF : Fits I κ sg) (c : Pos) :
    (kindAny I c (fun m => m == .dust || isRepeater m)).eval (nuOf I κ sg J) = true ↔
      (kindsOf (decode κ)).wire c := by
  rw [eval_kindAny hF]
  simp only [kindsOf, decode]
  cases κ c <;> simp [kmOf, decodeKind, isRepeater]

/--
**The `Feeds` rule families hold for every default-mode `PhiSol` layout.** Soundness,
justification and coverage of `lateFamilies` over every grounded tuple, for a layout that
solves Φ in `Mode.formula` with the instance's order configuration (any optional rule
groups), labelled by `sg` with truth tables `pw` (`hl`), whose `Unpowered` cells are the
constant-off labels (`hunp`) and with no `given` cells.
-/
theorem late_hold (hP : PhiSol Mode.formula I.cfg fl I.pins κ pw J) (hF : Fits I κ sg)
    (hl : ∀ q, q < I.cases → ∀ p, pw q p = pwOf I sg q p)
    (hunp : ∀ p, J.unpowered p ↔ unpOf I sg p = true) (hgiven : ∀ p, ¬ J.given p) :
    LateHold I (nuOf I κ sg J) := by
  have hsite : ∀ c a k, κ c = .switch a k → I.isSwitchSite c a k = true :=
    fun c a k h => hP.site c a k h
  have hsound := hP.eager.sound
  have horder := hP.eager.order
  have hbd := hP.eager.bounded
  intro fam hfam it hit
  simp only [lateFamilies, List.mem_cons, List.not_mem_nil, or_false] at hfam
  rcases hfam with rfl | rfl | rfl
  · -- soundness
    obtain ⟨⟨⟨s, t, f, j⟩, R⟩, hx, hit⟩ := List.mem_flatMap.mp hit
    obtain ⟨hs, ht, hev⟩ := feedTuples_eval (J := J) hF hsite hx
    dsimp only at hs ht hev hit
    obtain ⟨k, hk, hit⟩ := List.mem_flatMap.mp hit
    rw [List.mem_range] at hk
    have hsrc : (if (f == Source.solid && j == Sink.dust) = true then strongF I k s
        else powered I k s).eval (nuOf I κ sg J) = true ↔
        (toElectrical (decode κ) pw).delivered k ⟨s, t, f, j⟩ := by
      simp only [Electrical.delivered, toElectrical]
      by_cases hsd : f = .solid ∧ j = .dust
      · obtain ⟨rfl, rfl⟩ := hsd
        simp [eval_strongF hF hl hk]
      · have : (f == Source.solid && j == Sink.dust) = false := by
          cases f <;> cases j <;> simp_all
        simp only [this, hsd, Bool.false_eq_true, ite_false, eval_poweredPw hF hl hk]
    have hS := fun hfe => hsound ⟨s, t, f, j⟩ k hfe (fun h => h.2)
    rcases List.mem_append.mp hit with hit | hit
    · rw [List.mem_singleton] at hit; subst hit
      simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil, RF.eval_c,
        RF.eval_not, Bool.true_and, Bool.not_false, Bool.and_true, Bool.or_eq_true,
        Bool.not_eq_true', Bool.and_eq_false_iff, hev, eval_poweredPw hF hl hk]
      by_cases hfe : Geo.feeds (decode κ) s t f j = true
      · by_cases hd : (if (f == Source.solid && j == Sink.dust) = true then strongF I k s
            else powered I k s).eval (nuOf I κ sg J) = true
        · right
          exact (hS hfe).1 rfl (hsrc.mp hd)
        · left; right; simpa using hd
      · left; left; simpa using hfe
    · split at hit
      · rw [List.mem_singleton] at hit; subst hit
        simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil, RF.eval_c,
          RF.eval_not, Bool.true_and, Bool.not_false, Bool.and_true, Bool.or_eq_true,
          Bool.not_eq_true', Bool.and_eq_false_iff, hev, eval_poweredPw hF hl hk]
        rename_i hj
        by_cases hfe : Geo.feeds (decode κ) s t f j = true
        · by_cases hpt : pw k t = true
          · right
            apply hsrc.mpr
            refine (hS hfe).2 ?_ hpt
            simp only [Mode.formula, bne_iff_ne, ne_eq]
            cases j <;> simp_all
          · left; right; simpa using hpt
        · left; left; simpa using hfe
      · simp at hit
  · -- justification
    obtain ⟨⟨⟨s, t, f, j⟩, R⟩, hx, hit⟩ := List.mem_flatMap.mp hit
    obtain ⟨hs, ht, hev⟩ := feedTuples_eval (J := J) hF hsite hx
    dsimp only at hs ht hev hit
    have hused : nuOf I κ sg J (.contrib s t f j) = true ↔ J.contrib ⟨s, t, f, j⟩ := by
      simp [nuOf, hs, ht]
    have hO := fun hc => horder ⟨s, t, f, j⟩ (hgiven t) hc
    have hrk : ∀ c, J.rank c ≤ I.rankLevels := fun c => (hbd c).1
    have hsg : ∀ c, J.stage c ≤ I.stageLevels := fun c => (hbd c).2
    simp only [List.mem_append, List.mem_singleton] at hit
    rcases hit with ((rfl | hit) | hit)
    · simp only [Item.Holds, RF.eval_imp, RF.eval_atom, hev, Bool.or_eq_true, Bool.not_eq_true']
      by_cases hc : J.contrib ⟨s, t, f, j⟩
      · right; exact (hO hc).1
      · left; exact Bool.eq_false_iff.mpr (fun h => hc (hused.mp h))
    · split at hit
      · split at hit
        · rw [List.mem_singleton] at hit; subst hit
          rename_i hj hlev
          simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil,
            RF.eval_atom, RF.eval_not, RF.eval_c, Bool.not_false, Bool.and_true,
            eval_stageLt hsg, valIn, hs, ht, ite_true, Bool.or_eq_true, Bool.not_eq_true',
            decide_eq_true_eq]
          by_cases hc : J.contrib ⟨s, t, f, j⟩
          · right
            exact (hO hc).2.1 (by simpa using hj) hlev (fun h => h)
          · left; exact Bool.eq_false_iff.mpr (fun h => hc (hused.mp h))
        · simp at hit
      · rename_i hj
        rw [List.mem_append] at hit
        rcases hit with hit | hit
        · split at hit
          · rw [List.mem_singleton] at hit; subst hit
            rename_i hlev
            simp only [Item.Holds, RF.eval_imp, RF.eval_atom, eval_rankLt hrk, valIn, hs, ht,
              ite_true, Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq]
            by_cases hc : J.contrib ⟨s, t, f, j⟩
            · right
              exact (hO hc).2.2.1 (by simpa using hj) ⟨hlev, rfl⟩
            · left; exact Bool.eq_false_iff.mpr (fun h => hc (hused.mp h))
          · simp at hit
        · split at hit
          · rw [List.mem_singleton] at hit; subst hit
            rename_i hlev
            simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil,
              RF.eval_atom, RF.eval_not, RF.eval_c, Bool.not_false, Bool.and_true,
              eval_stageLe hsg, valIn, hs, ht, ite_true, Bool.or_eq_true, Bool.not_eq_true',
              decide_eq_true_eq]
            by_cases hc : J.contrib ⟨s, t, f, j⟩
            · right
              exact (hO hc).2.2.2.1 (by simpa using hj) hlev (fun h => h.2)
            · left; exact Bool.eq_false_iff.mpr (fun h => hc (hused.mp h))
          · simp at hit
    · split at hit
      · rw [List.mem_singleton] at hit; subst hit
        rename_i hj
        simp only [Item.Holds, RF.eval_imp, RF.eval_atom, RF.eval_not, eval_unpowered hF,
          Bool.or_eq_true, Bool.not_eq_true']
        by_cases hc : J.contrib ⟨s, t, f, j⟩
        · right
          have := (hO hc).2.2.2.2 (by simpa using hj)
          rw [hunp] at this
          simpa using this
        · left; exact Bool.eq_false_iff.mpr (fun h => hc (hused.mp h))
      · simp at hit
  · -- coverage
    obtain ⟨c, hc, hit⟩ := List.mem_flatMap.mp hit
    have hin := mem_cells.mp hc
    have hcov := hP.eager.coverage c (hgiven c)
    -- a contribution into `c` is a tuple of `into`
    have hinto : ∀ e : Feed Pos, J.contrib e → e.dst = c →
        ∃ R, ((e.src, c, e.source, e.sink), R) ∈ (feedTuples I).filter
          (fun x => x.1.2.1 == c) ∧ nuOf I κ sg J (.contrib e.src c e.source e.sink) = true := by
      intro e he hd
      have hf := (horder e (hgiven e.dst) he).1
      have hf' : Geo.feeds (decode κ) e.src c e.source e.sink = true := by
        rw [← hd]; exact hf
      have hsrc := inside_of_ne_air hF (feeds_src_ne_air hf')
      obtain ⟨R, hR⟩ := feedTuples_complete hF hsite hsrc hin hf'
      refine ⟨R, List.mem_filter.mpr ⟨hR, by simp⟩, ?_⟩
      simp only [nuOf, hsrc, hin, Bool.true_and, decide_eq_true_eq]
      rw [← hd]; exact he
    rcases List.mem_append.mp hit with hit | hit
    · rw [List.mem_singleton] at hit; subst hit
      simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil,
        Bool.and_true, RF.eval_not, eval_unpowered hF, Bool.or_eq_true, Bool.not_eq_true',
        Bool.and_eq_false_iff, RF.eval_or]
      by_cases hw : (kindAny I c (fun m => m == .dust || isRepeater m)).eval (nuOf I κ sg J) = true
      · by_cases hu : unpOf I sg c = true
        · left; right; simpa using hu
        · right
          obtain ⟨e, he, hd, hj⟩ := hcov.1 ((eval_wire hF c).mp hw) (by rw [hunp]; exact hu)
          obtain ⟨R, hR, hv⟩ := hinto e he hd
          rw [List.any_eq_true]
          refine ⟨RF.atom (.contrib e.src c e.source e.sink),
            List.mem_filterMap.mpr ⟨_, hR, ?_⟩, by simpa using hv⟩
          simp [hj]
      · left; left; simpa using hw
    · obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hit
      rw [List.mem_range] at hk
      simp only [Item.Holds, RF.eval_imp, RF.eval_and, List.all_cons, List.all_nil,
        Bool.and_true, RF.eval_c, Bool.true_and, eval_poweredPw hF hl hk, eval_kSolid hF,
        Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_false_iff, RF.eval_or]
      by_cases hp : pw k c = true
      · by_cases hso : (decode κ c).isSolid = true
        · right
          obtain ⟨e, he, hd, hj, hpe⟩ := hcov.2 k hp (by simpa [kindsOf, isSolid_iff] using hso)
          obtain ⟨R, hR, hv⟩ := hinto e he hd
          rw [List.any_eq_true]
          refine ⟨RF.and [.atom (.contrib e.src c e.source e.sink), powered I k e.src],
            List.mem_filterMap.mpr ⟨_, hR, ?_⟩, ?_⟩
          · simp [hj]
          · simp only [RF.eval_and, List.all_cons, List.all_nil, RF.eval_atom, hv,
              eval_poweredPw hF hl hk, Bool.true_and, Bool.and_true]
            exact hpe
        · left; right; simpa using hso
      · left; left; simpa using hp

end Late

end RedstoneFormal.CnfGround

/-! ## End to end without `LateHold` -/

namespace RedstoneFormal.CnfGround

open RedstoneFormal.Physics RedstoneFormal.Geo RedstoneFormal.Domain.PhiMirror

/-- `LateHold` is a theorem for every default-mode `PhiSol` with the vocabulary labelling. -/
theorem lateHold_of_phi {I : Inst} {fl : Flags} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool}
    {J : Justification Pos} {sg : Pos → Option Nat}
    (hP : PhiSol Mode.formula I.cfg fl I.pins κ pw J) (hV : Vocab I κ pw J sg) :
    LateHold I (nuOf I κ sg J) :=
  late_hold hP (fits_of_phi hP hV) hV.label hV.unpJ hV.noGiven

/--
**No default-mode `PhiSol` layout within the budget, without `LateHold`.** If `cnf-check`
accepts the dump (`r.ok`), the instance is well formed (`Inst.wf`), and Lean's verified
LRAT checker accepts a refutation of the final CNF, then no layout `κ` with truth tables
`pw`, justification `J` and vocabulary labelling `sg` solves Φ in the default mode
(`Mode.formula`, the instance's order configuration, any optional rule groups `fl`) within
`max_blocks`. The remaining hypothesis on the layout side is `Vocab`.
-/
theorem no_phi_layout_of_lrat_wf' {d : Dump} {finalCnf : Array (List Lit)} {numVars : Nat}
    {r : Report} (h : check d finalCnf numVars = .ok r) (hok : r.ok = true)
    (hwf : d.inst.wf = true) (proof : Array Std.Tactic.BVDecide.LRAT.IntAction)
    (hl : Std.Tactic.BVDecide.LRAT.check proof (dimacsCnf finalCnf.toList) = true)
    {fl : Flags} {κ : Pos → Geo.Kind Nat} {pw : Nat → Pos → Bool}
    {J : Justification Pos} {sg : Pos → Option Nat}
    (hP : PhiSol Mode.formula d.inst.cfg fl d.inst.pins κ pw J) (hV : Vocab d.inst κ pw J sg)
    (hcost : ∀ b, d.inst.maxBlocks = some b → cost d.inst κ ≤ b) : False :=
  no_phi_layout_of_lrat_wf h hok hwf proof hl hP hV hcost (lateHold_of_phi hP hV)

end RedstoneFormal.CnfGround
