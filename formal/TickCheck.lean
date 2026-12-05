import Lean.Data.Json
import Std.Data.HashMap
import RedstoneFormal.TickExec
import RedstoneFormal.Examples

/-!
# `lake exe tick-check`: Rust cycle traces against S1 runs (P5)

Reads the JSON-lines fixtures that `cargo test --release --test
lean_tick_differential` writes to `target/lean-tick/` and replays every
recorded simulator run with the Lean tick semantics.

* The start state is the Rust one (all torches lit and repeaters off for a fresh
  run; the Rust settled state of input `j` for a transition `j → k`), with the
  levers already at input `k`, the dust relaxed and every unstable gate scheduled
  (`startState`).
* The Lean run is `runFast`, which equals the verified `runDet` (`runFast_eq`):
  due updates fire one at a time in cell order. Rust cycle `t` is compared with
  Lean tick `t` (`runFast … t`), gate by gate (torches, repeaters, levers).
  Repeater delay `d` is mapped to `rep = d + 2`, the simulator's latency in
  cycles (`rust_cycle_latencies`).
* `syncStep` is a diagnostic second run: all due gates read the state at the
  start of the tick, as the simulator's cycle does.

Each run gets one verdict (see `docs/lean_g1_run_observation.md`). Exit code 1
on parse errors or on a verdict marked as a finding.
-/

open Lean
open RedstoneFormal.Physics

namespace RedstoneFormal.TickCheck

/-! ## Parsing -/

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

def parseKey (s : String) : Except String Pos :=
  match (s.splitOn ",").map String.toInt? with
  | [some x, some y, some z] => pure ⟨x, y, z⟩
  | _ => throw s!"bad cell key {s}"

def showPos (p : Pos) : String := s!"{p.x},{p.y},{p.z}"

def getStr (j : Json) (k : String) : Except String String := do (← j.getObjVal? k).getStr?

def parseBlock (j : Json) : Except String (Pos × Block) := do
  let p ← parsePos (← j.getObjVal? "pos")
  let b ← match ← getStr j "kind" with
    | "solid" => pure Block.solid
    | "dust" => pure Block.dust
    | "torch" => Block.torch <$> parseAttach (← getStr j "attach")
    | "repeater" => Block.repeater <$> parseDir4 (← getStr j "dir")
    | "switch" => Block.switch <$> parseAttach (← getStr j "attach")
    | k => throw s!"bad kind {k}"
  return (p, b)

def parseKeys (j : Json) : Except String (List Pos) := do
  (← j.getArr?).toList.mapM fun k => do parseKey (← k.getStr?)

structure RustRun where
  to : Nat
  /-- The input and gate frame the start was settled for (transitions). -/
  start : Option (Nat × Nat)
  status : String
  frames : Array Nat
  burnedOut : List Pos

structure Fixture where
  id : String
  blocks : List (Pos × Block)
  gates : List Pos
  switches : List Pos
  delay : Nat
  runs : List RustRun

def parseRun (j : Json) : Except String RustRun := do
  let start ← match j.getObjVal? "from" with
    | .ok f => pure (some (← f.getNat?, ← (← j.getObjVal? "start").getNat?))
    | .error _ => pure none
  return {
    to := ← (← j.getObjVal? "to").getNat?
    start
    status := ← getStr j "status"
    frames := (← (← (← j.getObjVal? "frames").getArr?).mapM Json.getNat?)
    burnedOut := ← parseKeys (← j.getObjVal? "burned_out") }

def parseFixture (line : String) : Except String Fixture := do
  let j ← Json.parse line
  return {
    id := ← getStr j "id"
    blocks := ← (← (← j.getObjVal? "blocks").getArr?).toList.mapM parseBlock
    gates := ← parseKeys (← j.getObjVal? "gates")
    switches := ← parseKeys (← j.getObjVal? "switches")
    delay := ← (← j.getObjVal? "repeater_delay").getNat?
    runs := ← (← (← j.getObjVal? "runs").getArr?).toList.mapM parseRun }

/-! ## Running Lean -/

def indexOf (l : List Pos) (p : Pos) : Option Nat := l.idxOf? p

/-- Gate outputs as a bitmask over `gates` (the Rust frame format). -/
def mask (gates : List Pos) (st : State) : Nat :=
  gates.zipIdx.foldl (fun m (p, i) => if st.lit p then m ||| (1 <<< i) else m) 0

def pendSig (gates : List Pos) (pend : Pos → Option Nat) : List Nat :=
  gates.map fun p => match pend p with | some k => k + 1 | none => 0

/-- How a Lean run ends: settled at tick `t` in frame `m`, or periodic. -/
inductive Outcome where
  | settled (t m : Nat)
  | oscillates (start period : Nat)
  | open_ (ticks : Nat)
  deriving Repr, BEq

def Outcome.name : Outcome → String
  | .settled .. => "settles"
  | .oscillates .. => "oscillates"
  | .open_ .. => "open"

/-- Ticks run at most. Every observed period is far below it. -/
def horizon : Nat := 2048

/--
Run `step` from `s0`, record the frames of ticks `1 … n`, and decide the outcome:
quiet (nothing pending after tick ≥ 1, hence settled by `tick_sched`) or a repeated
(gate frame, pending counters) pair. Dust is a function of the gates in a finite
world (`dust_unique`), so the pair determines the state.
-/
def runLean (gates cells : List Pos) (step : TState → TState) (s0 : TState) (n : Nat) :
    Array Nat × Outcome := Id.run do
  let mut s := s0
  let mut frames : Array Nat := #[]
  let mut seen : Std.HashMap (Nat × List Nat) Nat := {}
  let mut outcome := Outcome.open_ horizon
  for t in [1:horizon + 1] do
    s := step s
    let m := mask gates s.st
    if t ≤ n then frames := frames.push m
    if outcome == Outcome.open_ horizon then
      if cells.all (fun p => s.pend p == none) then
        outcome := .settled t m
      else
        let key := (m, pendSig gates s.pend)
        match seen.get? key with
        | some t0 => outcome := .oscillates t0 (t - t0)
        | none => seen := seen.insert key t
    if t ≥ n && outcome != Outcome.open_ horizon then break
  return (frames, outcome)

/-! ## Verdicts -/

structure Counts where
  map : Std.HashMap String Nat := {}

def Counts.bump (c : Counts) (k : String) (n : Nat := 1) : Counts :=
  ⟨c.map.insert k (c.map.getD k 0 + n)⟩

def framesAgree (rust lean : Array Nat) : Bool :=
  rust.size == lean.size && (rust.zip lean).all fun (a, b) => a == b

/-- First tick (1-based) where the frames differ. -/
def firstDiff (rust lean : Array Nat) : Option Nat :=
  ((rust.zip lean).toList.zipIdx.find? fun ((a, b), _) => a != b).map (·.2 + 1)

def kindOf (blocks : List (Pos × Block)) (p : Pos) : String :=
  match ((blocks.find? (·.1 == p)).map (·.2) : Option Block) with
  | some (.torch _) => "torch"
  | some (.repeater _) => "repeater"
  | some (.switch _) => "lever"
  | _ => "other"

/-- Gate kinds that differ in the first differing frame. -/
def diffKinds (fx : Fixture) (a b : Nat) : String :=
  let ks := fx.gates.zipIdx.filterMap fun (p, i) =>
    if a.testBit i != b.testBit i then some (kindOf fx.blocks p) else none
  ",".intercalate (ks.eraseDups.mergeSort (· ≤ ·))

structure Verdict where
  name : String
  detail : String := ""
  finding : Bool := false

/-- Where two frame sequences first differ, and which gate kinds differ there. -/
def diffAt (fx : Fixture) (rust lean : Array Nat) : String :=
  match firstDiff rust lean with
  | some t => s!"t={t} {diffKinds fx (rust[t-1]!) (lean[t-1]!)}"
  | none => if rust.size == lean.size then "same" else "length"

def judge (fx : Fixture) (r : RustRun) (det sync : Array Nat × Outcome) : Verdict :=
  let (dFrames, dOut) := det
  let (sFrames, sOut) := sync
  let rustFinal := r.frames.back?.getD 0
  let exactDet := framesAgree r.frames dFrames
  let exactSync := framesAgree r.frames sFrames
  -- first difference of the cell-order run, then of the synchronous run
  let diffs := s!"det {diffAt fx r.frames dFrames}; sync " ++
    (if exactSync then "exact" else diffAt fx r.frames sFrames)
  if r.status == "error" then { name := "rust-error", finding := true }
  else if r.status == "limit" then
    match dOut with
    | .oscillates .. =>
      { name := "both-oscillate",
        detail := if exactDet then "frames-exact" else if exactSync then "sync-frames-exact"
          else s!"frames-differ; {diffs}" }
    | .settled .. =>
      { name := "rust-oscillates-lean-settles",
        detail := s!"sync-{sOut.name}" ++ (if exactSync then ",sync-frames-exact" else s!"; {diffs}") }
    | .open_ _ => { name := "rust-oscillates-lean-open", finding := true }
  else if !r.burnedOut.isEmpty then
    match dOut with
    | .settled _ m => { name := "burnout", detail := if m == rustFinal then "lean-settles-same"
        else "lean-settles-different" }
    | o => { name := "burnout", detail := s!"lean-{o.name}" }
  else
    match dOut with
    | .settled t m =>
      if m != rustFinal then
        { name := "final-differs", detail := diffs, finding := true }
      else if exactDet then
        { name := "exact", detail := if t ≤ r.frames.size then "" else "lean-later" }
      else { name := "same-final", detail := diffs }
    | o => { name := s!"rust-settles-lean-{o.name}", finding := true }

/-! ## Files -/

partial def forLines (h : IO.FS.Handle) (f : String → IO Unit) : IO Unit := do
  let line ← h.getLine
  if line.isEmpty then return
  let line := line.trimAsciiEnd.toString
  unless line.isEmpty do f line
  forLines h f

def showFrames (fx : Fixture) (fs : Array Nat) : String :=
  let one := fun (m : Nat) => "{" ++ ",".intercalate (fx.gates.zipIdx.filterMap fun (p, i) =>
    if m.testBit i then some (showPos p) else none) ++ "}"
  " ".intercalate (fs.toList.take 12 |>.map one) ++ (if fs.size > 12 then " …" else "")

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
      let w : World := World.ofList fx.blocks
      let cells := fx.blocks.map (·.1)
      let rep : Pos → Nat := fun _ => fx.delay + 2
      counts.modify (·.bump s!"{file}|worlds")
      for r in fx.runs do
        let input : Pos → Bool := fun p => match indexOf fx.switches p with
          | some i => r.to.testBit i
          | none => false
        let lit : Pos → Bool := fun p =>
          match w p with
          | .switch _ => input p
          | .torch _ => match r.start with
            | none => true
            | some (_, m) => match indexOf fx.gates p with
              | some i => m.testBit i
              | none => false
          | .repeater _ => match r.start with
            | none => false
            | some (_, m) => match indexOf fx.gates p with
              | some i => m.testBit i
              | none => false
          | _ => false
        let s0 := startState w input rep cells lit
        let n := r.frames.size
        let det := runLean fx.gates cells (stepFast w input rep cells) s0 n
        let sync := runLean fx.gates cells (syncStep w input rep cells) s0 n
        let v := judge fx r det sync
        let via := if r.start.isSome then "trans" else "fresh"
        counts.modify (·.bump s!"{file}|{via}|{v.name}")
        unless v.detail.isEmpty do
          counts.modify (·.bump s!"{file}|{via}|{v.name}|{v.detail}")
        if v.finding then errors.modify (· + 1)
        let tag := s!"{v.name}|{v.detail}"
        let seen := (← shown.get).getD tag 0
        if v.name != "exact" && seen < examples then
          shown.modify (·.insert tag (seen + 1))
          IO.println s!"-- example {v.name} ({v.detail}) {fx.id} {via} {r.start.map (·.1)}>{r.to} rust={r.status}"
          IO.println s!"   blocks {", ".intercalate (fx.blocks.map fun (p, b) => s!"{showPos p}:{repr b}")}"
          IO.println s!"   rust  {showFrames fx r.frames}"
          IO.println s!"   lean  {showFrames fx det.1} => {repr det.2}"
          IO.println s!"   sync  {showFrames fx sync.1} => {repr sync.2}"

end RedstoneFormal.TickCheck

open RedstoneFormal.TickCheck in
def main (args : List String) : IO UInt32 := do
  -- `tick-check [DIR] [--examples N]`
  let rec parse : List String → Option String × Nat
    | "--examples" :: n :: rest => let (d, _) := parse rest; (d, n.toNat?.getD 2)
    | d :: rest => let (_, n) := parse rest; (some d, n)
    | [] => (none, 2)
  let (dirArg, examples) := parse args
  let dir : System.FilePath := dirArg.getD "../target/lean-tick"
  let entries ← dir.readDir
  let files := (entries.filter (·.path.extension == some "jsonl")).map (·.path)
  let files := files.qsort (·.toString < ·.toString)
  if files.isEmpty then
    IO.eprintln s!"no .jsonl fixtures in {dir}; run `cargo test --release --test lean_tick_differential` first"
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
    IO.eprintln s!"{e} parse errors or findings"
    return 1
  return 0
