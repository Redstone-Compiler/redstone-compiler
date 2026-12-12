import RedstoneFormal.SpecAtCheck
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

def decode (l : Layout) : Except String (Target × Array Block) := do
  let #[x,y,z] := l.size | throw "invalid size"
  let b : Box := ⟨x,y,z⟩
  unless x > 0 && y > 0 && z > 0 && l.kinds.size == b.size &&
      l.kinds.all (· < numKinds) do throw "invalid layout"
  let some t := target? l.name b | throw "unknown target"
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

def main (args : List String) : IO UInt32 := do
  match args with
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
    IO.eprintln "usage: spec-at-check [--generate layout.json] cert.json"
    return 2
