import Lean.Data.Json
import Std.Data.HashMap
import RedstoneFormal.Physics
import RedstoneFormal.Examples

/-!
# `lake exe diff-check`: Rust settled states against `settledOn`

Reads the JSON-lines fixtures that `cargo test --release --test lean_differential`
writes to `target/lean-diff/` (one world per line, format in
`docs/lean_differential_p1.md`) and judges every Rust record with
`RedstoneFormal.Physics.settledOn`.

For each world and lever assignment it also enumerates every Boolean assignment
of the torches and repeaters, solves the dust levels (they are unique once the
components are fixed) and keeps the assignments that `settledOn` accepts: these
are *all* settled states of the Lean semantics. A record is then classified:

* `agree` / `agree-ambiguous`: Rust's state is settled; Lean has one / several;
* `both-unstable`: Rust hit its cycle or event limit and Lean has no settled state;
* `rust-unstable`: Rust hit its limit although Lean has a settled state;
* `mismatch-unique` / `mismatch-ambiguous` / `rust-settled-lean-none`: Rust
  stopped in a state that `settledOn` rejects, while Lean has one / several /
  no settled state;
* `rust-error`: the simulator failed for another reason;
* `unenumerated-rust-settled` / `-rejected` / `-unstable`: the world is too
  large to enumerate (`enumerable`), so only Rust's own state is judged.

A fresh record that hit a limit may carry `alt`: the same inputs started from
other torch states. Its first settled state is judged too (`…|alt|…` counts).

The dust shapes Rust stored in NBT are compared with `points`.
-/

open Lean
open RedstoneFormal.Physics

namespace RedstoneFormal.DiffCheck

/-! ## Fixture parsing -/

def parseDir4 : String → Except String Dir4
  | "east" => pure .east
  | "west" => pure .west
  | "north" => pure .north
  | "south" => pure .south
  | s => throw s!"bad direction {s}"

def parseAttach : String → Except String Attach
  | "floor" => pure .floor
  | s => Attach.wall <$> parseDir4 s

def parsePos (j : Json) : Except String Pos := do
  match (← j.getArr?).toList with
  | [x, y, z] => return ⟨← x.getInt?, ← y.getInt?, ← z.getInt?⟩
  | _ => throw "a position has three coordinates"

/-- Cells are keyed `"x,y,z"` in maps and lists. -/
def parseKey (s : String) : Except String Pos :=
  match (s.splitOn ",").map String.toInt? with
  | [some x, some y, some z] => pure ⟨x, y, z⟩
  | _ => throw s!"bad cell key {s}"

def showPos (p : Pos) : String := s!"{p.x},{p.y},{p.z}"

def getStrField (j : Json) (k : String) : Except String String := do
  (← j.getObjVal? k).getStr?

def parseBlock (j : Json) : Except String (Pos × Block) := do
  let p ← parsePos (← j.getObjVal? "pos")
  let b ← match ← getStrField j "kind" with
    | "solid" => pure Block.solid
    | "dust" => pure Block.dust
    | "torch" => Block.torch <$> parseAttach (← getStrField j "attach")
    | "repeater" => Block.repeater <$> parseDir4 (← getStrField j "dir")
    | "switch" => Block.switch <$> parseAttach (← getStrField j "attach")
    | k => throw s!"bad kind {k}"
  return (p, b)

def parseKeys (j : Json) : Except String (List Pos) := do
  (← j.getArr?).toList.mapM fun k => do parseKey (← k.getStr?)

def parseKeyMap {α : Type} (j : Json) (f : Json → Except String α) :
    Except String (List (Pos × α)) := do
  (← j.getObj?).toList.mapM fun (k, v) => do return (← parseKey k, ← f v)

structure RustState where
  status : String
  message : String := ""
  lit : List Pos := []
  level : List (Pos × Nat) := []
  burnedOut : List Pos := []
  locked : List Pos := []

def parseRust (j : Json) : Except String RustState := do
  let status ← getStrField j "status"
  if status != "ok" then return { status, message := ← getStrField j "message" }
  return {
    status
    lit := ← parseKeys (← j.getObjVal? "lit")
    level := ← parseKeyMap (← j.getObjVal? "level") Json.getNat?
    burnedOut := ← parseKeys (← j.getObjVal? "burned_out")
    locked := ← parseKeys (← j.getObjVal? "locked") }

/-- A fresh run that hit a limit, retried from the other torch assignments. -/
structure AltStarts where
  tried : Nat
  settled : Nat
  /-- The first start that settled. -/
  first : Option RustState

structure Record where
  via : String
  inputs : List (Pos × Bool)
  rust : RustState
  alt : Option AltStarts := none

def parseAlt (j : Json) : Except String AltStarts := do
  let first ← match j.getObjVal? "rust" with
    | .ok .null | .error _ => pure none
    | .ok r => some <$> parseRust r
  return { tried := ← (← j.getObjVal? "tried").getNat?,
           settled := ← (← j.getObjVal? "settled").getNat?, first }

def parseRecord (j : Json) : Except String Record := do
  let alt ← match j.getObjVal? "alt" with
    | .ok a => some <$> parseAlt a
    | .error _ => pure none
  return {
    via := ← getStrField j "via"
    inputs := ← parseKeyMap (← j.getObjVal? "inputs") Json.getBool?
    rust := ← parseRust (← j.getObjVal? "rust")
    alt }

structure Fixture where
  id : String
  dim : Nat × Nat × Nat
  blocks : List (Pos × Block)
  nbtStatus : String
  nbtDim : List Nat := []
  nbtShape : List (Pos × List Dir4) := []
  nbtKindMismatch : List Pos := []
  records : List Record

def parseFixture (line : String) : Except String Fixture := do
  let j ← Json.parse line
  let dim ← match (← (← j.getObjVal? "dim").getArr?).toList with
    | [x, y, z] => pure (← x.getNat?, ← y.getNat?, ← z.getNat?)
    | _ => throw "dim has three sizes"
  let nbt ← j.getObjVal? "nbt"
  let nbtStatus ← getStrField nbt "status"
  let (nbtDim, nbtShape, nbtKindMismatch) ← if nbtStatus == "ok" then do
      let d ← (← nbt.getObjVal? "dim").getArr?
      pure (← d.toList.mapM Json.getNat?,
        ← parseKeyMap (← nbt.getObjVal? "shape") fun v => do
            (← v.getArr?).toList.mapM fun s => do parseDir4 (← s.getStr?),
        ← parseKeys (← nbt.getObjVal? "kind_mismatch"))
    else pure ([], [], [])
  return {
    id := ← getStrField j "id"
    dim
    blocks := ← (← (← j.getObjVal? "blocks").getArr?).toList.mapM parseBlock
    nbtStatus, nbtDim, nbtShape, nbtKindMismatch
    records := ← (← (← j.getObjVal? "cases").getArr?).toList.mapM parseRecord }

/-! ## Judging a record -/

instance : Hashable Pos := ⟨fun p => hash (p.x, p.y, p.z)⟩

/--
The blocks in a hash map: P3 worlds have thousands of cells. A `World` built
from it is `fun p => m.getD p .air`, the same function as `World.ofList blocks`
when each cell is listed once (the fixtures do). Build the map as a value
first: a `def` returning `World` is compiled as a two-argument function, and
its partial application rebuilt the map at every lookup.
-/
def blockMap (blocks : List (Pos × Block)) : Std.HashMap Pos Block :=
  blocks.foldl (fun m (p, b) => m.insert p b) {}

def boxCells : Nat × Nat × Nat → List Pos
  | (sx, sy, sz) =>
    (List.range sz).flatMap fun (z : Nat) => (List.range sy).flatMap fun (y : Nat) =>
      (List.range sx).map fun (x : Nat) => (⟨x, y, z⟩ : Pos)

def lookupNat (l : List (Pos × Nat)) (p : Pos) : Nat :=
  ((l.find? (·.1 == p)).map (·.2)).getD 0

def lookupBool (l : List (Pos × Bool)) (p : Pos) : Bool :=
  ((l.find? (·.1 == p)).map (·.2)).getD false

def stateOfMaps (lit : Std.HashSet Pos) (level : Std.HashMap Pos Nat) : State :=
  { lit := fun p => lit.contains p, level := fun p => level.getD p 0 }

/-- Rust's state as a Lean `State`, looked up in hash maps (P3 worlds have
thousands of torches and dust). -/

def RustState.toState (r : RustState) : State :=
  stateOfMaps (r.lit.foldl (·.insert ·) {}) (r.level.foldl (fun m (p, l) => m.insert p l) {})

/--
The dust levels for fixed torch, repeater and lever states: iterate
`dustTarget` from zero. The iteration is monotone and every level is at most 15,
so it reaches the unique fixed point within `16 * (n + 1)` rounds.
-/
def solveLevels (w : World) (lit : Pos → Bool) (dusts : List Pos) : List (Pos × Nat) :=
  let rec go : Nat → List (Pos × Nat) → List (Pos × Nat)
    | 0, cur => cur
    | fuel + 1, cur =>
      let st : State := ⟨lit, lookupNat cur⟩
      let next := dusts.map fun p => (p, dustTarget w st p)
      if next == cur then cur else go fuel next
  go (16 * (dusts.length + 1)) (dusts.map (·, 0))

structure LeanSettled where
  lit : List Pos
  levels : List (Pos × Nat)

def components (blocks : List (Pos × Block)) : List Pos :=
  blocks.filterMap fun (p, b) => match b with
    | .torch _ | .repeater _ => some p
    | _ => none

def dustsOf (blocks : List (Pos × Block)) : List Pos :=
  blocks.filterMap fun (p, b) => if b == .dust then some p else none

/-- At most this many torches and repeaters are enumerated (`2 ^ n` assignments). -/
def maxComponents : Nat := 16

/--
Lean's settled states are enumerated only when `2 ^ components * cells` is at
most this (about a million `cellSettled` evaluations per lever assignment).
Larger worlds (P3) are judged by `settledOn` of Rust's state alone.
-/
def maxEnumerationWork : Nat := 2 ^ 20

def enumerable (blocks : List (Pos × Block)) (cells : List Pos) : Bool :=
  let n := (components blocks).length
  n ≤ maxComponents && 2 ^ n * cells.length ≤ maxEnumerationWork

/-- Every settled state of the world under lever inputs `input`. -/
def leanSettledStates (w : World) (cells : List Pos) (blocks : List (Pos × Block))
    (input : Pos → Bool) : List LeanSettled :=
  let comps := components blocks
  let dusts := dustsOf blocks
  let levers := blocks.filterMap fun (p, b) => match b with
    | .switch _ => if input p then some p else none
    | _ => none
  (List.range (2 ^ comps.length)).filterMap fun mask =>
    let litAll := levers ++ (comps.zipIdx.filterMap fun (p, i) =>
      if mask.testBit i then some p else none)
    let lit := fun p => litAll.contains p
    let levels := solveLevels w lit dusts
    if settledOn w ⟨lit, lookupNat levels⟩ input cells then some ⟨litAll, levels⟩ else none

def sameSet (a b : List Pos) : Bool := a.all b.contains && b.all a.contains

/-- Rust's record restricted to what a Lean settled state determines. -/
def matchesLean (blocks : List (Pos × Block)) (r : RustState) (s : LeanSettled) : Bool :=
  let relevant := fun p => (blocks.find? (·.1 == p)).any fun (_, b) => match b with
    | .torch _ | .repeater _ | .switch _ => true
    | _ => false
  sameSet (r.lit.filter relevant) s.lit &&
    (dustsOf blocks).all fun p => lookupNat r.level p == lookupNat s.levels p

def kindName : Block → String
  | .air => "air"
  | .solid => "solid"
  | .dust => "dust"
  | .torch _ => "torch"
  | .repeater _ => "repeater"
  | .switch _ => "switch"

def pathOf (via : String) : String :=
  if via == "settle" || via == "fresh" then via else "transition"

structure Verdict where
  name : String
  /-- Kinds of the cells `cellSettled` rejects, for mismatches. -/
  signature : String := ""
  leanStates : List LeanSettled := []
  failing : List Pos := []

def judge (fx : Fixture) (w : World) (cells : List Pos) (r : Record)
    (states : Option (List LeanSettled)) (offStates : Nat) : Verdict :=
  match states with
  | none =>
    -- Too many torches and repeaters to enumerate Lean's settled states; still
    -- judge Rust's own state.
    if r.rust.status == "limit" then { name := "unenumerated-rust-unstable" }
    else if r.rust.status != "ok" then { name := "rust-error" }
    else
      let st := r.rust.toState
      let input := lookupBool r.inputs
      if settledOn w st input cells then { name := "unenumerated-rust-settled" }
      else
        let failing := cells.filter fun p => !cellSettled w st input p
        let kinds := (failing.map fun p => kindName (w p)).foldl
          (fun acc k => if acc.contains k then acc else acc ++ [k]) []
        let burnt := if r.rust.burnedOut.isEmpty then "" else "burnout-"
        { name := burnt ++ "unenumerated-rust-rejected", signature := ",".intercalate kinds, failing }
  | some states =>
    let input := lookupBool r.inputs
    let n := states.length
    if r.rust.status != "ok" then
      if r.rust.status == "limit" then
        -- The verifier's path starts from the settled all-off world, so an
        -- all-off oscillation makes every later case of the world fail too.
        let initial := r.rust.message.startsWith "initial settle"
        { name := if n == 0 then "both-unstable"
            else if initial then
              if offStates == 0 then "rust-unstable-initial(all-off lean none)"
              else "rust-unstable-initial(all-off lean settled)"
            else if n == 1 then "rust-unstable" else "rust-unstable-ambiguous"
          leanStates := states }
      else { name := "rust-error", leanStates := states }
    else
      let st := r.rust.toState
      if settledOn w st input cells then
        if states.any (matchesLean fx.blocks r.rust) then
          { name := if n == 1 then "agree" else "agree-ambiguous", leanStates := states }
        else { name := "internal-not-enumerated", leanStates := states }
      else
        let failing := cells.filter fun p => !cellSettled w st input p
        let kinds := (failing.map fun p => kindName (w p)).foldl
          (fun acc k => if acc.contains k then acc else acc ++ [k]) []
        -- A burned-out torch is Rust's stand-in for an oscillation; S0 has none.
        let burnt := if r.rust.burnedOut.isEmpty then "" else "burnout-"
        { name := burnt ++ (if n == 0 then "rust-settled-lean-none"
            else if n == 1 then "mismatch-unique" else "mismatch-ambiguous")
          signature := ",".intercalate kinds
          leanStates := states, failing }

/-! ## Reporting -/

structure Counts where
  map : Std.HashMap String Nat := {}

def Counts.bump (c : Counts) (k : String) : Counts :=
  { map := c.map.insert k (c.map.getD k 0 + 1) }

def showState (s : LeanSettled) : String :=
  let lit := ", ".intercalate (s.lit.map showPos)
  let lv := ", ".intercalate (s.levels.map fun (p, l) => s!"{showPos p}={l}")
  s!"lit [{lit}] level [{lv}]"

def showRecord (r : Record) : String :=
  let inputs := ", ".intercalate (r.inputs.map fun (p, b) => s!"{showPos p}={b}")
  let rust := if r.rust.status == "ok" then
      showState ⟨r.rust.lit, r.rust.level⟩ ++
        (if r.rust.burnedOut.isEmpty then "" else
          s!" burned_out [{", ".intercalate (r.rust.burnedOut.map showPos)}]")
    else s!"{r.rust.status} ({r.rust.message})"
  s!"via {r.via} inputs [{inputs}] rust: {rust}"

def showDir4 : Dir4 → String
  | .east => "E" | .west => "W" | .north => "N" | .south => "S"

def showAttach : Attach → String
  | .floor => "floor"
  | .wall d => showDir4 d

/-- `solid`, `dust`, `torch(E)`, `rep(W)`, `lever(floor)`, ... -/
def showBlock : Block → String
  | .air => "air"
  | .solid => "solid"
  | .dust => "dust"
  | .torch a => s!"torch({showAttach a})"
  | .repeater d => s!"rep({showDir4 d})"
  | .switch a => s!"lever({showAttach a})"

def showBlocks (blocks : List (Pos × Block)) : String :=
  " ".intercalate (blocks.map fun (p, b) => s!"{showPos p}:{showBlock b}")

/-- The NBT check: stored shape versus `points`, round-trip kinds and size. -/
def nbtVerdicts (fx : Fixture) (w : World) : List String :=
  if fx.nbtStatus != "ok" then ["nbt-error"] else
  let (sx, sy, sz) := fx.dim
  let dimV := if fx.nbtDim == [sx, sy, sz] then "nbt-dim-same" else "nbt-dim-changed"
  let kindV := if fx.nbtKindMismatch.isEmpty then "nbt-kinds-same" else "nbt-kinds-changed"
  let shapes := (dustsOf fx.blocks).map fun p =>
    let stored := ((fx.nbtShape.find? (·.1 == p)).map (·.2)).getD []
    let lean := Dir4.all.filter (points w p)
    if lean.all stored.contains && stored.all lean.contains then "nbt-dust-shape-agree"
    else "nbt-dust-shape-mismatch"
  dimV :: kindV :: shapes

/--
Geometric interactions present in a world, named after the rsdsl `Feeds` rules
(source → sink), for the coverage report. Presence only: whether the source is
ever on is not checked here.
-/
def interactions (w : World) (blocks : List (Pos × Block)) : List String :=
  let dirs6 : List Dir6 := Dir6.all
  let readsFrom (r n : Pos) : Bool := Dir4.all.any fun e => w r == .repeater e && r.step4 e == n
  let hard (b : Pos) : Bool := (w b).isSolid &&
    ((w (b.step .down)).isTorch ||
      Dir4.all.any (fun d => w (b.step4 d) == .repeater d) ||
      Attach.all.any (fun a => w (b.step a.dir.opposite) == .switch a))
  let found := blocks.flatMap fun (c, b) =>
    match b with
    | .dust =>
      (Dir4.all.flatMap fun d =>
        let n := c.step4 d
        (if (w n).isDust then ["dust→dust flat"] else []) ++
        (if !(w (c.step .up)).isSolid && (w (n.step .up)).isDust then ["dust→dust stair"] else []) ++
        (if points w c d && (w n).isSolid then ["dust→solid pointed"] else []) ++
        (if readsFrom n c then ["dust→repeater"] else [])) ++
      (if (w (c.step .down)).isSolid then ["dust→solid below"] else [])
    | .torch a =>
      (dirs6.flatMap fun e =>
        let n := c.step e
        (if e != a.dir && (w n).isDust then ["torch→dust"] else []) ++
        (if readsFrom n c then ["torch→repeater"] else [])) ++
      (if (w (c.step .up)).isSolid then ["torch→solid above"] else []) ++
      ["solid→torch (support)"]
    | .repeater d =>
      let out := c.step4 d.opposite
      match w out with
      | .solid => ["repeater→solid"]
      | .dust => ["repeater→dust"]
      | .repeater e => if e == d then ["repeater→repeater"] else []
      | _ => []
    | .switch a =>
      ["switch→solid (attached)"] ++
      (dirs6.flatMap fun e =>
        let n := c.step e
        if e == a.dir then []
        else (if (w n).isDust then ["switch→dust"] else []) ++
          (if readsFrom n c then ["switch→repeater"] else [])) ++
      (if Attach.all.any (fun t => w ((c.step a.dir).step t.dir.opposite) == .torch t)
        then ["switch→torch support (C32)"] else [])
    | .solid =>
      (Dir4.all.flatMap fun d => if readsFrom (c.step4 d) c then ["solid→repeater"] else []) ++
      (if hard c && dirs6.any (fun e => (w (c.step e)).isDust) then ["strong solid→dust"] else [])
    | .air => []
  found.foldl (fun acc k => if acc.contains k then acc else acc ++ [k]) []

/-- How many examples of each non-agreeing verdict to print by default. -/
def defaultExamples : Nat := 3

def boring (name : String) : Bool :=
  name == "agree" || name == "agree-ambiguous" || name == "both-unstable" ||
    name == "unenumerated-rust-settled"

partial def forLines (h : IO.FS.Handle) (f : String → IO Unit) : IO Unit := do
  let line ← h.getLine
  if line.isEmpty then return
  let line := line.trimAsciiEnd.toString
  unless line.isEmpty do f line
  forLines h f

def checkFile (examples : Nat) (path : System.FilePath) (counts : IO.Ref Counts)
    (shown : IO.Ref (Std.HashMap String Nat)) (errors : IO.Ref Nat) : IO Unit := do
  let file := path.fileName.getD path.toString
  let h ← IO.FS.Handle.mk path .read
  forLines h fun line => do
    match parseFixture line with
    | .error e =>
      errors.modify (· + 1)
      IO.eprintln s!"{file}: parse error: {e}"
    | .ok fx =>
      let m := blockMap fx.blocks
      let w : World := fun p => m.getD p .air
      -- Air cells are settled in every state (`settled_of_settledOn`), so the
      -- occupied cells decide `Settled` for the whole box.
      let cells := fx.blocks.map (·.1)
      -- Symmetric images that Rust answers differently are extra lines.
      let file := if (fx.id.splitOn "-sym").length > 1 then s!"{file}|image" else s!"{file}|class"
      counts.modify (·.bump s!"{file}|worlds")
      for v in nbtVerdicts fx w do
        counts.modify (·.bump s!"{file}|nbt|{v}")
      for i in interactions w fx.blocks do
        counts.modify (·.bump s!"{file}|covers|{i}")
      let offStates := if enumerable fx.blocks cells then
          (leanSettledStates w cells fx.blocks (fun _ => false)).length else 0
      -- Settled states depend only on the inputs; compute each set once.
      let mut cache : List (List (Pos × Bool) × Option (List LeanSettled)) := []
      for r in fx.records do
        let key := r.inputs
        let states ← match cache.find? (fun (k, _) => k == key) with
          | some (_, s) => pure s
          | none => do
            let s := if enumerable fx.blocks cells then
                some (leanSettledStates w cells fx.blocks (lookupBool r.inputs))
              else none
            cache := (key, s) :: cache
            let n := match s with
              | none => "unenumerated"
              | some l => if l.length ≥ 2 then "2+" else toString l.length
            counts.modify (·.bump s!"{file}|inputs|lean-settled-states={n}")
            pure s
        let v := judge fx w cells r states offStates
        let path := pathOf r.via
        counts.modify (·.bump s!"{file}|{path}|{v.name}")
        if !r.rust.burnedOut.isEmpty then
          counts.modify (·.bump s!"{file}|{path}|with-burnout|{v.name}")
        if !r.rust.locked.isEmpty then
          counts.modify (·.bump s!"{file}|{path}|with-locked-repeater|{v.name}")
        if !v.signature.isEmpty then
          counts.modify (·.bump s!"{file}|{path}|{v.name}|failing:{v.signature}")
        -- A limit from the all-lit start: did another torch start settle, and
        -- is that state one of Lean's?
        if let some alt := r.alt then
          let altV := match alt.first with
            | none => "alt-none-settled"
            | some a =>
              let burnt := if a.burnedOut.isEmpty then "" else "burnout-"
              if settledOn w a.toState (lookupBool r.inputs) cells then
                match states with
                | some l => if l.any (matchesLean fx.blocks a) then burnt ++ "alt-agree"
                    else "alt-internal-not-enumerated"
                | none => burnt ++ "alt-rust-settled"
              else burnt ++ "alt-rejected"
          counts.modify (·.bump s!"{file}|{path}|alt|{v.name}|{altV}")
          if altV == "alt-internal-not-enumerated" then errors.modify (· + 1)
        if v.name == "internal-not-enumerated" then errors.modify (· + 1)
        let tag := s!"{v.name}|{v.signature}"
        let seen := (← shown.get).getD tag 0
        if !boring v.name && seen < examples then
          shown.modify (·.insert tag (seen + 1))
          IO.println s!"-- example {v.name}{if v.signature.isEmpty then "" else s!" ({v.signature})"} {fx.id}"
          IO.println s!"   blocks {showBlocks fx.blocks}"
          IO.println s!"   {showRecord r}"
          unless v.failing.isEmpty do
            IO.println s!"   settledOn fails at [{", ".intercalate (v.failing.map showPos)}]"
          for s in v.leanStates do
            IO.println s!"   lean settled: {showState s}"

end RedstoneFormal.DiffCheck

open RedstoneFormal.DiffCheck in
def main (args : List String) : IO UInt32 := do
  -- `diff-check [DIR] [--examples N]`
  let rec parse : List String → Option String × Nat
    | "--examples" :: n :: rest => let (d, _) := parse rest; (d, n.toNat?.getD defaultExamples)
    | d :: rest => let (_, n) := parse rest; (some d, n)
    | [] => (none, defaultExamples)
  let (dirArg, examples) := parse args
  let dir : System.FilePath := dirArg.getD "../target/lean-diff"
  let entries ← dir.readDir
  let files := (entries.filter (·.path.extension == some "jsonl")).map (·.path)
  let files := files.qsort (·.toString < ·.toString)
  if files.isEmpty then
    IO.eprintln s!"no .jsonl fixtures in {dir}; run `cargo test --release --test lean_differential` first"
    return 2
  let counts ← IO.mkRef ({} : Counts)
  let shown ← IO.mkRef ({} : Std.HashMap String Nat)
  let errors ← IO.mkRef 0
  for f in files do
    checkFile examples f counts shown errors
  IO.println "== summary (file|path|verdict count) =="
  let lines := (← counts.get).map.toList.map fun (k, v) => s!"{k} {v}"
  for l in lines.toArray.qsort (· < ·) do
    IO.println l
  let e ← errors.get
  if e > 0 then
    IO.eprintln s!"{e} parse or internal errors"
    return 1
  return 0
