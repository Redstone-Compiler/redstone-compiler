import RedstoneFormal.CnfGround
import RedstoneFormal.Phi
import RedstoneFormal.Physics

/-!
# Track V-CNF, part 2: the rsdsl rules of Φ, regrounded in Lean

`exact_placer.rsdsl`, default mode, restated as a Lean function from an instance
to the formulas the grounder must emit. Each rule is a list of `Item`s over
*atoms* (the rsdsl solver variables: `Kind[c] is m`, `Sig[c] is m`,
`Rank[c] >= v`, `Stage[c] >= v`, `Contrib(e)`, `Same[g, i]`). Derived concepts
(`Powered`, `Feeds`, `Conn`, `Points`, `Hard`, `Strong`, `Unpowered`, `Observe`, …)
are formulas over atoms, written here from the rsdsl text; the exported ones are
marked `RF.named` (rsdsl names them by a Tseitin variable, internal ones are inlined).

The *semantics* of this file is plain Boolean evaluation of `RF` under an atom
valuation (`RF.eval`). `CnfSound.lean` proves the pieces that turn a valuation
satisfying all `Item`s into a model of the accepted CNF (the encoder mirror, the
cardinality validator and the final-CNF trace checker); the glue through the
imperative `check` and the step from a Lean `PhiSol` solution to such a valuation
are not proved yet (`docs/cnf_grounding_check.md`, sections 4 and 6).

Supported configuration (anything else is rejected by `CnfCheck.lean`): the default
model parameters, combinational instance, no fixed/given/soft cells, no carry,
no `timing`, no merged dust, no case ranks, `symmetry_breaking`,
`canonical_source_ranks`, `require_useful` off, `min_torches = min_blocks = 0`.
-/

namespace RedstoneFormal.CnfGround

open RedstoneFormal.Physics

instance : Hashable Pos := ⟨fun p => hash (p.x, p.y, p.z)⟩

/-- `Kind[c]` members, with the switch's class as an index into the `Class` domain. -/
inductive KM where
  | air
  | solid
  | dust
  | torch (a : Attach)
  | repeater (d : Dir4)
  | switch (a : Attach) (k : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- The rsdsl solver variables (CNF atoms). -/
inductive Atom where
  | kind (c : Pos) (m : KM)
  /-- `Sig[c] is Carry(j)` (`some j`) or `Sig[c] is Empty` (`none`). -/
  | sig (c : Pos) (j : Option Nat)
  /-- `Rank[c] >= v`, `v ≥ 1`. -/
  | rank (c : Pos) (v : Nat)
  /-- `Stage[c] >= v`, `v ≥ 1`. -/
  | stage (c : Pos) (v : Nat)
  | contrib (s t : Pos) (f : Source) (j : Sink)
  | same (g i : Nat)
  deriving DecidableEq, Repr, Inhabited


/-! ## Text keys (the dump's spelling) -/

def posKey (p : Pos) : String := s!"{p.x},{p.y},{p.z}"

def dir4Name : Dir4 → String
  | .east => "East" | .west => "West" | .north => "North" | .south => "South"

def attachName : Attach → String
  | .floor => "Floor"
  | .wall d => dir4Name d

def kmKey : KM → String
  | .air => "Air" | .solid => "Solid" | .dust => "Dust"
  | .torch a => s!"Torch:{attachName a}"
  | .repeater d => s!"Repeater:{dir4Name d}"
  | .switch a k => s!"Switch:{attachName a}:#{k}"

def sourceName : Source → String
  | .dust => "FromDust" | .torch => "FromTorch" | .repeater => "FromRepeater"
  | .solid => "FromSolid" | .switch => "FromSwitch"

def sinkName : Sink → String
  | .dust => "DustSink" | .repeater => "RepeaterSink" | .solid => "SolidSink"

/-- The dump's text for an atom (`cnf_grounding.rs`, `atom` lines). -/
def Atom.key : Atom → String
  | .kind c m => s!"Kind {posKey c} {kmKey m}"
  | .sig c none => s!"Sig {posKey c} Empty"
  | .sig c (some j) => s!"Sig {posKey c} Carry:#{j}"
  | .rank c v => s!"Rank {posKey c} {v}"
  | .stage c v => s!"Stage {posKey c} {v}"
  | .contrib s t f j => s!"Contrib {posKey s} {posKey t} {sourceName f} {sinkName j}"
  | .same g i => s!"Same {g} {i}"

/-! ## Raw formulas -/

/-- A formula as the rsdsl text writes it, before resolution to CNF literals. -/
inductive RF where
  | c (b : Bool)
  | atom (x : Atom)
  | not (f : RF)
  | and (fs : List RF)
  | or (fs : List RF)
  | imp (a b : RF)
  | iff (a b : RF)
  /-- An exported `def` or a relation tuple: rsdsl names the formula by one literal. -/
  | named (f : RF)
  deriving Repr, Inhabited

namespace RF

/-- Plain Boolean meaning under an atom valuation. -/
def eval (ν : Atom → Bool) : RF → Bool
  | .c b => b
  | .atom x => ν x
  | .not f => !(eval ν f)
  | .and fs => fs.attach.all fun ⟨f, _⟩ => eval ν f
  | .or fs => fs.attach.any fun ⟨f, _⟩ => eval ν f
  | .imp a b => !(eval ν a) || eval ν b
  | .iff a b => eval ν a == eval ν b
  | .named f => eval ν f

def tt : RF := .c true
def ff : RF := .c false

end RF

/-! ## Instance -/

/-- What `CnfCheck` reads from the dump's instance part. -/
structure Inst where
  W : Nat
  L : Nat
  H : Nat
  cases : Nat
  /-- `on(j, k)` as a bit mask per class. -/
  on : Array Nat
  unpowered : List Nat
  inputClass : List Nat
  present : List Nat
  switchSite : List (Pos × Attach × Nat)
  outputs : Nat
  outputSite : List (Nat × Pos)
  outputClass : List (Nat × Nat)
  driving : List Nat
  solidOutput : List Nat
  mirror : List (Nat × Nat × Pos × Pos)
  rankLevels : Nat
  stageLevels : Nat
  maxBlocks : Option Nat
  mirrorTorches : Bool
  deriving Inhabited

namespace Inst

variable (I : Inst)

def classes : Nat := I.on.size

def onCase (j k : Nat) : Bool := (I.on.getD j 0) >>> k % 2 == 1

def inside (p : Pos) : Bool :=
  0 ≤ p.x && p.x < I.W && 0 ≤ p.y && p.y < I.L && 0 ≤ p.z && p.z < I.H

/-- Where rsdsl's `none` cell goes: far outside, so further steps stay outside. -/
def nowhere : Pos := ⟨-1000000, -1000000, -1000000⟩

/-- rsdsl `step(c, d)`: `none` (here `nowhere`) outside the grid. -/
def st (p : Pos) (d : Dir6) : Pos := if I.inside (p.step d) then p.step d else nowhere

def st4 (p : Pos) (d : Dir4) : Pos := I.st p d.toDir6

/-- Grid order of rsdsl `Cell` (x fastest is irrelevant: only sets are compared).
(V-CNF3: written with `flatMap` instead of nested `for` loops, same list, so that
membership is provable: `mem_cells`.) -/
def cells : List Pos :=
  (List.range I.H).flatMap fun (z : Nat) => (List.range I.L).flatMap fun (y : Nat) =>
    (List.range I.W).map fun (x : Nat) => (⟨x, y, z⟩ : Pos)

def isSwitchSite (c : Pos) (a : Attach) (k : Nat) : Bool :=
  I.switchSite.any fun (c', a', k') => c' == c && a' == a && k' == k

def switchAttach (c : Pos) (a : Attach) : Bool :=
  I.switchSite.any fun (c', a', _) => c' == c && a' == a

def outputSiteAt (o : Nat) (c : Pos) : Bool := I.outputSite.any fun (o', c') => o' == o && c' == c

/-- `outward_ok(c)`: a driving output may be observed at `c` (no fixed cells here). -/
def outwardOk (c : Pos) : Bool :=
  (List.range I.outputs).any fun o => I.outputSiteAt o c && I.driving.contains o

/-- The `Kind[c]` members whose guards hold (`choice Kind`, default instance). -/
def kindDomain (c : Pos) : List KM :=
  let has := I.inside
  [KM.air, .solid] ++
  (if has (I.st c .down) then [KM.dust] else []) ++
  (Attach.all.filter (fun a => has (I.st c a.dir))).map KM.torch ++
  (Dir4.all.filter (fun d => has (I.st c .down) && has (I.st4 c d) &&
      (has (I.st4 c d.opposite) || I.outwardOk c))).map KM.repeater ++
  (Attach.all.flatMap fun a => (List.range I.classes).filterMap fun k =>
      if I.isSwitchSite c a k then some (KM.switch a k) else none)

def sigDomain : List (Option Nat) := none :: (List.range I.classes).map some

end Inst

/-! ## Formula vocabulary (the rsdsl `def`s) -/

section Vocab

variable (I : Inst)

/-- `Kind[c] is m`; outside the box `@outside(Air)`. -/
def kindIs (c : Pos) (m : KM) : RF :=
  if I.inside c then (if (I.kindDomain c).contains m then .atom (.kind c m) else .c false)
  else .c (m == .air)

def kindAny (c : Pos) (p : KM → Bool) : RF :=
  if I.inside c then .or ((I.kindDomain c).filter p |>.map fun m => .atom (.kind c m))
  else .c (p .air)

def isTorch : KM → Bool | .torch _ => true | _ => false
def isRepeater : KM → Bool | .repeater _ => true | _ => false
def isSwitch : KM → Bool | .switch _ _ => true | _ => false
def isSwitchA (a : Attach) : KM → Bool | .switch a' _ => a' == a | _ => false

/-- `Carries[c, j]` = `Sig[c] is Carry(j)` (internal). -/
def carries (c : Pos) (j : Nat) : RF := .atom (.sig c (some j))

/-- `def Powered[k, c]` (exported). -/
def powered (k : Nat) (c : Pos) : RF :=
  .named (.or ((List.range I.classes).filter (I.onCase · k) |>.map (carries c)))

/-- `def Unpowered[c]` (exported). -/
def unpoweredF (c : Pos) : RF := .named (.or (I.unpowered.map (carries c)))

/-- `def Stick[c]` (internal). -/
def stick (c : Pos) : RF := kindAny I c fun m => m == .dust || isTorch m || isSwitch m

/-- `def Conn[c, d]` (exported). -/
def conn (c : Pos) (d : Dir4) : RF :=
  .named (.and [kindIs I c .dust, .or [
    stick I (I.st4 c d),
    kindAny I (I.st4 c d) (fun m => m == .repeater d || m == .repeater d.opposite),
    .and [.not (kindIs I (I.st c .up) .solid), kindIs I (I.st (I.st4 c d) .up) .dust],
    .and [.not (kindIs I (I.st4 c d) .solid), kindIs I (I.st (I.st4 c d) .down) .dust]]])

/-- `def Points[c, d]` (exported). -/
def points (c : Pos) (d : Dir4) : RF :=
  .named (.and [kindIs I c .dust,
    .or [conn I c d, .and (d.perp.map fun p => .not (conn I c p))]])

/-- `def Strong[k, c]` (internal). -/
def strongF (k : Nat) (c : Pos) : RF :=
  .and [kindIs I c .solid, .or [
    .and [kindAny I (I.st c .down) isTorch, powered I k (I.st c .down)],
    .or (Dir4.all.map fun d => .and [kindIs I (I.st4 c d) (.repeater d), powered I k (I.st4 c d)]),
    .or (Attach.all.map fun a =>
      .and [kindAny I (I.st c a.dir.opposite) (isSwitchA a), powered I k (I.st c a.dir.opposite)])]]

/-- `def Hard[c]` (exported). -/
def hardF (c : Pos) : RF :=
  .named (.and [kindIs I c .solid, .or [
    kindAny I (I.st c .down) isTorch,
    .or (Dir4.all.map fun d => kindIs I (I.st4 c d) (.repeater d)),
    .or (Attach.all.map fun a => kindAny I (I.st c a.dir.opposite) (isSwitchA a))]])

/-- `def Observe[o, c]` (exported), default outputs (not partial). -/
def observe (o : Nat) (c : Pos) : RF :=
  if !I.outputSiteAt o c then .c false else
  .named (.and [
    (if I.driving.contains o then
        .or [kindAny I c isTorch,
             .or (Dir4.all.filterMap fun d =>
               if !I.inside (I.st4 c d.opposite) then some (kindIs I c (.repeater d)) else none)]
     else if I.solidOutput.contains o then kindIs I c .solid
     else kindAny I c (fun m => m == .dust || isRepeater m || isTorch m)),
    .or (I.outputClass.filterMap fun (o', j) => if o' == o then some (carries c j) else none)])

end Vocab

/-! ## Rules -/

/-- rsdsl `CardOp`. -/
inductive CardOp where
  | le
  | ge
  | eq
  deriving DecidableEq, Repr, Inhabited

/-- What one rsdsl statement asks for. -/
inductive Item where
  /-- `require f` (folds a unit or a conjunction of units into later formulas). -/
  | req (f : RF)
  /-- `require count(items) op k`; `pairwise` is `@encoding(pairwise)`. -/
  | card (items : List RF) (op : CardOp) (k : Int) (pairwise : Bool)
  /-- A choice's `exactly one option` (`ground_choice`). -/
  | choice (opts : List Atom)
  /-- An integer's order chain `I >= v+1 -> I >= v` (`ground_int`). -/
  | chain (lits : List Atom)
  deriving Inhabited

/-- A rule family label (the rsdsl rule's text label) and its items. -/
abbrev Family := String × List Item

section Rules

variable (I : Inst)

def strictlyBelow (ge : Nat → RF) (ge' : Nat → RF) (hi : Nat) (d : Nat) : RF :=
  -- `a + d <= b`: for all v in 0..=hi, `a >= v -> b >= v + d`
  .and ((List.range (hi + 1)).map fun v => .or [.not (ge v), ge' (v + d)])

/-- `Rank[c] >= v` as rsdsl `ge_lit` (true at `v ≤ 0`, false above the range). -/
def rankGe (c : Pos) (v : Nat) : RF :=
  if v == 0 then .c true else if v > I.rankLevels then .c false else .atom (.rank c v)

def stageGe (c : Pos) (v : Nat) : RF :=
  if v == 0 then .c true else if v > I.stageLevels then .c false else .atom (.stage c v)

/-- `Rank[s] < Rank[t]`. -/
def rankLt (s t : Pos) : RF := strictlyBelow (rankGe I s) (rankGe I t) I.rankLevels 1
def stageLt (s t : Pos) : RF := strictlyBelow (stageGe I s) (stageGe I t) I.stageLevels 1
def stageLe (s t : Pos) : RF := strictlyBelow (stageGe I s) (stageGe I t) I.stageLevels 0

/-- Choices and integers (`정의`/`선택` labels). -/
def declFamilies : List Family :=
  [("선택: Kind", I.cells.map fun c => .choice ((I.kindDomain c).map (.kind c))),
   ("선택: Sig", I.cells.map fun c => .choice ((I.sigDomain).map (.sig c))),
   ("정의: Rank", I.cells.map fun c => .chain ((List.range I.rankLevels).map fun v => .rank c (v+1))),
   ("정의: Stage", I.cells.map fun c => .chain ((List.range I.stageLevels).map fun v => .stage c (v+1)))]

/-- Rules that read no relation, in file order (rsdsl grounds them first). -/
def earlyFamilies : List Family :=
  [ ("가루·리피터·바닥 토치는 아래 칸이 블록이어야 함", I.cells.map fun c =>
      .req (.imp (kindAny I c fun m => m == .dust || isRepeater m || m == .torch .floor)
                 (kindIs I (I.st c .down) .solid))),
    ("벽 토치·스위치는 붙은 쪽 칸이 블록이어야 함", I.cells.flatMap fun c => Attach.all.flatMap fun a =>
      (if a != .floor then [Item.req (.imp (kindIs I c (.torch a)) (kindIs I (I.st c a.dir) .solid))]
       else []) ++
      [.req (.imp (kindAny I c (isSwitchA a)) (kindIs I (I.st c a.dir) .solid))]),
    ("입력마다 스위치는 정확히 하나", (List.range I.classes).filterMap fun k =>
      if I.inputClass.contains k && I.present.contains k then
        some (.card (I.switchSite.filterMap fun (c, a, j) =>
          if j == k then some (kindIs I c (.switch a k)) else none) .eq 1 false)
      else none),
    ("블록 개수 상한", match I.maxBlocks with
      | some b => [.card (I.cells.map fun c => .not (kindIs I c .air)) .le b false]
      | none => []),
    ("차 있는 칸만 신호를 실음", I.cells.map fun c =>
      .req (.iff (kindIs I c .air) (.atom (.sig c none)))),
    ("'꺼짐' 신호는 블록만 (허용 시 죽은 가루/리피터도)", I.cells.map fun c =>
      .req (.imp (unpoweredF I c) (.or [kindIs I c .solid, .c false]))),
    ("스위치는 자기 입력 신호만 실음", I.switchSite.map fun (c, a, k) =>
      .req (.imp (kindIs I c (.switch a k)) (carries c k))),
    ("토치는 반드시 꺼짐이 아닌 신호를 실음", I.cells.map fun c =>
      .req (.imp (kindAny I c isTorch)
        (.and [.or ((List.range I.classes).map (carries c)), .not (unpoweredF I c)]))),
    ("리피터가 다른 리피터 옆구리를 치면 잠김 → 금지", I.cells.flatMap fun c =>
      Dir4.all.flatMap fun d => d.perp.map fun p =>
        .req (.not (.and [kindIs I c (.repeater d), kindIs I (I.st4 c d.opposite) (.repeater p)]))),
    ("스위치 옆 블록의 약전원은 토치는 무시하고 리피터는 받음 → 그런 배치 금지",
      I.cells.flatMap fun c => Attach.all.flatMap fun a =>
        if !I.switchAttach c a then [] else
        Dir6.all.flatMap fun d => if d == a.dir then [] else
          let t := I.st c d
          (Attach.all.map fun b =>
            Item.req (.not (.and [kindAny I c (isSwitchA a), kindIs I (I.st t b.dir.opposite) (.torch b)]))) ++
          (Dir4.all.map fun e =>
            Item.req (.not (.and [kindAny I c (isSwitchA a), kindIs I t .solid,
              kindIs I (I.st4 t e) (.repeater e.opposite)])))),
    ("토치는 받침 블록의 반대, 받침보다 높은 단계", I.cells.flatMap fun c => Attach.all.flatMap fun a =>
      let support := I.st c a.dir
      if !(I.kindDomain c).contains (.torch a) then [] else
      ((List.range I.cases).map fun k =>
        Item.req (.imp (.and [.c true, kindIs I c (.torch a)])
          (.iff (powered I k c) (.not (powered I k support))))) ++
      (if I.stageLevels > 0 then [Item.req (.imp (kindIs I c (.torch a)) (stageLt I support c))] else [])),
    ("대칭 제거: 상자를 뒤집은 배치 가운데 사전순으로 앞선 것만", I.mirror.flatMap fun (g, i, c, m) =>
      let x := if I.mirrorTorches then kindAny I c isTorch else .not (kindIs I c .air)
      let y := if I.mirrorTorches then kindAny I m isTorch else .not (kindIs I m .air)
      (if i == 0 then [Item.req (.atom (.same g i))] else []) ++
      [.req (.imp (.and [.atom (.same g i), x]) y),
       .req (.imp (.and [.atom (.same g i), .iff x y]) (.atom (.same g (i + 1))))]),
    ("출력: 허용된 위치에서 관측", (List.range I.outputs).map fun o =>
      .req (.or (I.cells.filter (I.outputSiteAt o) |>.map (observe I o))))
  ]

/-- The six "전원 관계" rules: `(src, dst, from, to)` and one contribution each. -/
def feedContribs : List ((Pos × Pos × Source × Sink) × RF) :=
  I.cells.flatMap fun c =>
    -- 가루 ↔ 옆 가루 / 계단 가루
    (Dir4.all.flatMap fun d =>
      let up := I.st (I.st4 c d) .up
      let stair := RF.and [kindIs I c .dust, kindIs I up .dust, .not (kindIs I (I.st c .up) .solid)]
      [((c, I.st4 c d, .dust, .dust), .and [kindIs I c .dust, kindIs I (I.st4 c d) .dust]),
       ((c, up, .dust, .dust), stair),
       ((up, c, .dust, .dust), stair)]) ++
    -- 가루 → 받침·가리키는 블록(약전원), 뒤에서 읽는 리피터
    [((c, I.st c .down, .dust, .solid), kindIs I c .dust)] ++
    (Dir4.all.flatMap fun d =>
      [((c, I.st4 c d, .dust, .solid), .and [points I c d, kindIs I (I.st4 c d) .solid]),
       ((c, I.st4 c d, .dust, .repeater),
         .and [kindIs I c .dust, kindIs I (I.st4 c d) (.repeater d.opposite)])]) ++
    -- 토치 → 주변 가루·리피터, 위 블록(강전원)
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
    -- 리피터 → 앞쪽 블록/가루/같은 방향 리피터
    (Dir4.all.flatMap fun d =>
      let out := I.st4 c d.opposite
      [((c, out, .repeater, .solid), .and [kindIs I c (.repeater d), kindIs I out .solid]),
       ((c, out, .repeater, .dust), .and [kindIs I c (.repeater d), kindIs I out .dust]),
       ((c, out, .repeater, .repeater), .and [kindIs I c (.repeater d), kindIs I out (.repeater d)])]) ++
    -- 블록 → 읽는 리피터; 강전원 블록 → 주변 가루
    (Dir4.all.map fun d =>
      ((c, I.st4 c d, .solid, .repeater), RF.and [kindIs I c .solid, kindIs I (I.st4 c d) (.repeater d.opposite)])) ++
    (Dir6.all.map fun d => ((c, I.st c d, .solid, .dust), RF.and [hardF I c, kindIs I (I.st c d) .dust])) ++
    -- 스위치 → 붙은 블록(강전원), 주변 가루·리피터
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
         | _ => [])))

/-- The rules that iterate `Feeds`, given its tuples (as `(key, tuple formula)`). -/
def lateFamilies (tuples : List ((Pos × Pos × Source × Sink) × RF)) : List Family :=
  let cases := List.range I.cases
  [ ("건전성: 원천이 켜지면 받는 쪽도 켜짐 (가루·리피터는 원천과 똑같은 신호)",
      tuples.flatMap fun ((s, t, f, j), feeds) =>
        let strong := f == .solid && j == .dust
        cases.flatMap fun k =>
          let source := if strong then strongF I k s else powered I k s
          [Item.req (.imp (.and [.c true, feeds, source, .not (.c false)]) (powered I k t))] ++
          (if j == .repeater || j == .dust then
            [Item.req (.imp (.and [.c true, feeds, powered I k t, .not (.c false)]) source)] else [])),
    ("정당화: 기여 관계, 순위·단계 순서", tuples.flatMap fun ((s, t, f, j), feeds) =>
      let used := RF.atom (.contrib s t f j)
      [Item.req (.imp used feeds)] ++
      (if j == .repeater then
        (if I.stageLevels > 0 then [Item.req (.imp (.and [used, .not (.c false)]) (stageLt I s t))] else [])
       else
        (if I.rankLevels > 0 then [Item.req (.imp used (rankLt I s t))] else []) ++
        (if I.stageLevels > 0 then [Item.req (.imp (.and [used, .not (.c false)]) (stageLe I s t))] else [])) ++
      (if j != .solid then [Item.req (.imp used (.not (unpoweredF I s)))] else [])),
    ("켜진 것은 켜진 원천이 있어야 함", I.cells.flatMap fun c =>
      let into := tuples.filter fun ((_, t, _, _), _) => t == c
      [Item.req (.imp (.and [kindAny I c (fun m => m == .dust || isRepeater m), .not (unpoweredF I c)])
          (.or (into.filterMap fun ((s, t, f, j), _) =>
            if j != .solid then some (.atom (.contrib s t f j)) else none)))] ++
      (cases.map fun k =>
        Item.req (.imp (.and [.c true, powered I k c, kindIs I c .solid])
          (.or (into.filterMap fun ((s, t, f, j), _) =>
            if j == .solid then some (.and [.atom (.contrib s t f j), powered I k s]) else none)))))
  ]

end Rules

end RedstoneFormal.CnfGround
