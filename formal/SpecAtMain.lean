import CarryAt
import Lean.Data.Json

/-! JSON codec and untrusted hint generator for the pinned layout checker. -/

open Lean RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Core RedstoneFormal.Search.Lib
open RedstoneFormal.Spec RedstoneFormal.Spec.Pinned

structure Layout where
  name : String
  size : Array Nat
  inputs : Array (Array Nat)
  outputs : Array (Array Nat)
  kinds : Array Nat
  count : Nat
  deriving ToJson, FromJson

structure FileCert where
  layout : Layout
  stages : Array Nat
  rows : Array (Array Nat)
  deriving ToJson, FromJson

def xyz (p : Pos) : Array Nat := #[p.x.toNat, p.y.toNat, p.z.toNat]

private def pinAt (pins : Array (Array Nat)) (i : Nat) : Pos :=
  match pins.getD i #[] with
  | #[x,y,z] => ⟨x,y,z⟩
  | _ => ⟨0,0,0⟩

def decode (l : Layout) (carry : Option Nat := none) : Except String (Target × Array Block) := do
  let #[x,y,z] := l.size | throw "invalid size"
  let b : Box := ⟨x,y,z⟩
  unless x > 0 && y > 0 && z > 0 && l.kinds.size == b.size &&
      l.kinds.all (· < numKinds) do throw "invalid layout"
  -- A dynamic target is only available through the explicit carry command.
  let target := match carry with
    | none => target? l.name b
    | some n => carryTarget b n (pinAt l.inputs) (pinAt l.outputs)
  let some t := target | throw "unknown target"
  unless l.inputs == ((List.range t.I.n).map (xyz ∘ t.lev)).toArray &&
      l.outputs == ((List.range t.I.outs.length).map (xyz ∘ t.out)).toArray do
    throw "pin mismatch"
  return (t, l.kinds.map kindOf)

/-- Build the weighted graph once, then relax its edges. The checker
independently checks every feed and every torch support. -/
def stagesFor (b : Box) (w : World) (nz : List Pos) : Array Nat := Id.run do
  let mut edges : Array (Nat × Nat × Nat) := #[]
  for p in nz do
    if let .torch a := w p then
      edges := edges.push (cellIdx b (p.step a.dir), cellIdx b p, 1)
    for q in nearby p do
      if w q == .air then continue
      for f in allSources do
        for j in allSinks do
          if feeds w p q f j then
            edges := edges.push (cellIdx b p, cellIdx b q, if j == .repeater then 1 else 0)
  let mut σ := Array.replicate b.size 0
  for _ in [:nz.length] do
    let mut changed := false
    for (s,t,d) in edges do
      let v := σ.getD s 0 + d
      if v > σ.getD t 0 then
        σ := σ.set! t v
        changed := true
    if !changed then break
  return σ

/-- Synchronous rounds on active cells. No convergence assumption is needed
for soundness, since every final hint is checked by settledOn. -/
def hint (b : Box) (w : World) (active : List Pos) (inp : Pos → Bool) : Array Nat := Id.run do
  let mut a := Array.replicate b.size 0
  for _ in [:16 * (active.length + 1)] do
    let st := rowState b a
    let mut changes := #[]
    for p in active do
      let v := match w p with
        | .dust => dustTarget w st p
        | .switch _ => (inp p).toNat
        | .torch d => (!blockPowered w st (p.step d.dir)).toNat
        | .repeater d => (repeaterInput w st p d).toNat
        | _ => 0
      let i := cellIdx b p
      if v != a[i]! then changes := changes.push (i,v)
    if changes.isEmpty then break
    for (i,v) in changes do a := a.set! i v
  return a

def generate (l : Layout) : Except String FileCert := do
  let (t, ks) ← decode l
  let b := t.I.box
  let w := arrWorld b ks
  let nz := nonAir b w
  if t.I.n > 4 then throw "use --stream for large instances"
  let stages := stagesFor b w nz
  let active := nz.filter (fun p => w p != .solid)
  let rows := (List.range (2 ^ t.I.n)).map fun x => hint b w active (pinEnc t.I.n t.lev x)
  return ⟨l, stages, rows.toArray⟩

def verify (c : FileCert) : Except String String := do
  let (t, ks) ← decode c.layout
  let b := t.I.box
  let w := arrWorld b ks
  let nz := nonAir b w
  let cert : Cert := ⟨ks, c.layout.count, c.stages, c.rows⟩
  unless check t cert do
    unless supportCheck w nz do throw "support"
    unless pinsOK t w nz do throw "pins"
    unless stageOK w nz (Pinned.read b c.stages) do throw "stage"
    unless c.rows.size == 2 ^ t.I.n do throw "row count"
    for x in [:c.rows.size] do
      let a := c.rows[x]!
      unless a.size == b.size && canonical b w a do throw "encoding"
      unless settledOn w (rowState b a) (pinEnc t.I.n t.lev x) nz do throw "state"
    unless rowsOK t w nz c.rows do throw "output"
    throw "size or count"
  return s!"{c.layout.name} PASS wire={t.lower} blocks={cert.count} cases={c.rows.size}"

def histogram (ks : Array Block) : Array Nat := Id.run do
  let mut a := Array.replicate numKinds 0
  for k in ks do a := a.modify (kindIdx k) (· + 1)
  return a

def diagnoseSupport (w : World) (nz : List Pos) : String :=
  let bad := nz.filter fun p => !supportCheck w [p]
  let kinds := (bad.map fun p => match w p with
    | .switch _ => "lever"
    | .torch _ => "torch"
    | .dust => "dust"
    | .repeater _ => "repeater"
    | _ => "unknown").eraseDups
  s!"support-{String.intercalate "+" kinds} count={bad.length}"

/-- Sample timing is descriptive only. Acceptance is independent of profiling. -/
def profile (t : Target) (w : World) (nz : List Pos) (plan : Hints.Plan) : IO Unit := do
  let sample := min 64 (2 ^ t.I.n)
  let mut measured := 0
  let mut gen := 0
  let mut verifyNs := 0
  for i in [:sample] do
    let x := i * (2 ^ t.I.n - 1) / (sample - 1)
    let t0 ← IO.monoNanosNow
    let a := plan.eval x
    let t1 ← IO.monoNanosNow
    let ok := rowOK t w nz x (rowState t.I.box a)
    let t2 ← IO.monoNanosNow
    measured := measured + 1
    gen := gen + (t1 - t0)
    verifyNs := verifyNs + (t2 - t1)
    if !ok then break
  IO.println s!"sample={measured} hint_ns={gen/measured} row_ns={verifyNs/measured}"

def stream (l : Layout) (workers part : Nat) (allParts : Bool := false)
    (carry : Option Nat := none) : IO UInt32 := do
  let start ← IO.monoNanosNow
  let .ok (t, ks) := decode l carry | do
    let .error e := decode l carry | return 2
    IO.println s!"REJECT {e}"
    return 1
  let b := t.I.box
  let w := arrWorld b ks
  let nz := nonAir b w
  IO.println s!"hist={(toJson (histogram ks)).compress} wire={t.lower} blocks={nz.length}"
  unless supportCheck w nz do
    IO.println s!"REJECT {diagnoseSupport w nz}"
    return 1
  unless pinsOK t w nz do
    IO.println "REJECT pins"
    return 1
  unless l.count == nz.length do
    IO.println "REJECT count"
    return 1
  let stages := stagesFor b w nz
  let σ := Pinned.read b stages
  unless stageOK w nz σ do
    IO.println "REJECT stage"
    return 1
  let plan := Hints.compile t w nz σ
  let get := fun x => rowState b (plan.eval x)
  if t.I.n > 4 && part == 0 then profile t w nz plan
  let cert : Cert := ⟨ks, l.count, stages, #[]⟩
  let before ← IO.monoNanosNow
  let ok := if allParts then checkParallel t cert workers plan.eval
    else if workers == 1 then checkStream t cert 1 get
    else checkPart t cert workers part get
  let stop ← IO.monoNanosNow
  IO.println s!"workers={workers} check_us={(stop-before)/1000} total_us={(stop-start)/1000}"
  if ok then
    if allParts || workers == 1 then IO.println s!"PASS cases={2 ^ t.I.n}"
    else IO.println s!"PART {part}/{workers} domain={2 ^ t.I.n}"
    return 0
  let mut bad := 0
  let mut why := "structure"
  -- Diagnose in input order, independently of which task finished first.
  for x in [:2 ^ t.I.n] do
    if !allParts && x % workers != part then continue
    let st := get x
    if !(rowOK t w nz x st) then
      if bad == 0 then
        let reason := if settledOn w st (pinEnc t.I.n t.lev x) nz then "output" else "state"
        why := s!"{reason} first={x}"
      bad := bad + 1
      if t.I.n > 4 then break
  IO.println s!"REJECT {why} observed={bad}"
  return 1

def main (args : List String) : IO UInt32 := do
  match args with
  | ["--carry", bits, workers] =>
    let some n := bits.toNat? | return 2
    let some k := workers.toNat? | return 2
    unless 0 < n && n ≤ 8 && 0 < k && k ≤ 64 do return 2
    let l : Layout ← IO.ofExcept <| (Json.parse (← (← IO.getStdin).readToEnd)) >>= fromJson?
    stream l k 0 true (some n)
  | ["--parallel", workers] =>
    let some n := workers.toNat? | return 2
    unless 0 < n && n ≤ 64 do return 2
    let l : Layout ← IO.ofExcept <| (Json.parse (← (← IO.getStdin).readToEnd)) >>= fromJson?
    stream l n 0 true
  | ["--part", workers, part] =>
    let some n := workers.toNat? | return 2
    let some i := part.toNat? | return 2
    unless i < n && n ≤ 64 do return 2
    let l : Layout ← IO.ofExcept <| (Json.parse (← (← IO.getStdin).getLine)) >>= fromJson?
    stream l n i
  | ["--stream", path] =>
    let l : Layout ← IO.ofExcept <| (Json.parse (← IO.FS.readFile path)) >>= fromJson?
    stream l 1 0
  | ["--generate", src, dest] =>
    let l : Layout ← IO.ofExcept <| (Json.parse (← IO.FS.readFile src)) >>= fromJson?
    let c ← IO.ofExcept (generate l)
    IO.FS.writeFile dest (toJson c).compress
    return 0
  | [path] =>
    let c : FileCert ← IO.ofExcept <| (Json.parse (← IO.FS.readFile path)) >>= fromJson?
    let start ← IO.monoNanosNow
    let result := verify c
    let ns := (← IO.monoNanosNow) - start
    match result with
    | .ok msg => IO.println s!"{msg} check_us={ns / 1000}"; return 0
    | .error e => IO.eprintln s!"{c.layout.name} REJECT {e}"; return 1
  | _ =>
    IO.eprintln "usage: spec-at-check [--generate layout.json] cert.json | --stream layout.json | --parallel workers < layout.json | --part workers index < layout.json | --carry bits workers < layout.json"
    return 2
