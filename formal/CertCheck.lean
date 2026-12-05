import Lean.Data.Json
import RedstoneFormal.Certificate

/-!
# `lake exe cert-check`: judge M3 certificates

Reads the certificates that `cargo test --release --test lean_certificates`
writes to `target/lean-cert/*.json` (format in `docs/lean_certificate_checker.md`),
builds a `RedstoneFormal.Certificate.Certificate` from each and runs
`Certificate.checkRow` on every row. By `Certificate.check_sound`, a certificate
whose rows all pass has, in every row, a `Settled` state with the expected
outputs. This file (JSON → `Certificate`) is part of the trusted base.

A certificate is reported as

* `pass` — every row passes;
* `fail` — some row fails; the first failing rows list the cells where
  `cellSettled` is false and the outputs that differ;
* `outside-fragment` — the world has blocks the v0 semantics does not model
  (listed in the certificate's `unsupported`); no row is judged;
* `error` — the file does not parse.
-/

open Lean
open RedstoneFormal.Physics
open RedstoneFormal.Certificate

namespace RedstoneFormal.CertCheck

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

def str (j : Json) (k : String) : Except String String := do (← j.getObjVal? k).getStr?

def arr (j : Json) (k : String) : Except String (List Json) := do
  return (← (← j.getObjVal? k).getArr?).toList

def parseBlock (j : Json) : Except String (Pos × Block) := do
  let p ← parsePos (← j.getObjVal? "pos")
  let b ← match ← str j "kind" with
    | "solid" => pure Block.solid
    | "dust" => pure Block.dust
    | "torch" => Block.torch <$> parseAttach (← str j "attach")
    | "repeater" => Block.repeater <$> parseDir4 (← str j "dir")
    | "switch" => Block.switch <$> parseAttach (← str j "attach")
    | k => throw s!"bad kind {k}"
  return (p, b)

def parsePort (j : Json) : Except String Port := do
  return ⟨← str j "name", ← parsePos (← j.getObjVal? "pos")⟩

def parseBoolMap (j : Json) : Except String (List (String × Bool)) := do
  (← j.getObj?).toList.mapM fun (k, v) => do return (k, ← v.getBool?)

/-- Dense array over the box from `(position, value)` pairs; positions must be inside. -/
def dense {α : Type} (b : Box) (d : α) (entries : List (Pos × α)) : Except String (Array α) := do
  let mut a := Array.replicate (b.sx * b.sy * b.sz) d
  for (p, v) in entries do
    unless b.contains p do throw s!"cell {repr p} is outside the box"
    a := a.set! (b.index p) v
  return a

def parseRow (b : Box) (j : Json) : Except String Row := do
  let lit ← (← arr j "lit").mapM fun p => do return (← parsePos p, true)
  let level ← (← arr j "level").mapM fun e => do
    match (← e.getArr?).toList with
    | [x, y, z, l] => return ((⟨← x.getInt?, ← y.getInt?, ← z.getInt?⟩ : Pos), ← l.getNat?)
    | _ => throw "a level entry is [x, y, z, level]"
  return {
    label := ← str j "label"
    inputs := ← parseBoolMap (← j.getObjVal? "inputs")
    expect := ← parseBoolMap (← j.getObjVal? "expect")
    lit := ← dense b false lit
    level := ← dense b 0 level }

structure Parsed where
  id : String
  cert : Certificate
  rowCount : Nat
  unsupported : List String
  rustLocked : Nat
  rustBurnedOut : Nat

def parseCertificate (text : String) : Except String Parsed := do
  let j ← Json.parse text
  let fmt ← str j "format"
  unless fmt == "redstone-compiler.lean-cert.v1" do throw s!"unknown format {fmt}"
  let b ← match (← arr j "dim") with
    | [x, y, z] => pure (⟨← x.getNat?, ← y.getNat?, ← z.getNat?⟩ : Box)
    | _ => throw "dim has three sizes"
  let blocks ← (← arr j "blocks").mapM parseBlock
  let unsupported ← (← arr j "unsupported").mapM fun u => do
    return s!"{← str u "kind"}({(← u.getObjVal? "direction").compress})@{(← u.getObjVal? "pos").compress}"
  let rowsJ ← arr j "rows"
  let rows ← rowsJ.mapM (parseRow b)
  let count (k : String) : Except String Nat := do
    let mut n := 0
    for r in rowsJ do
      if (← (← (← r.getObjVal? "rust").getObjVal? k).getNat?) > 0 then n := n + 1
    return n
  return {
    id := ← str j "id"
    cert := {
      box := b
      blocks := ← dense b .air blocks
      inputs := ← (← arr j "inputs").mapM parsePort
      outputs := ← (← arr j "outputs").mapM parsePort
      rows }
    rowCount := rows.length
    unsupported
    rustLocked := ← count "locked"
    rustBurnedOut := ← count "burned_out" }

def showPos (p : Pos) : String := s!"{p.x},{p.y},{p.z}"

def showDir4 : Dir4 → String
  | .east => "E" | .west => "W" | .north => "N" | .south => "S"

def showBlock : Block → String
  | .air => "air"
  | .solid => "solid"
  | .dust => "dust"
  | .torch .floor => "torch(floor)"
  | .torch (.wall d) => s!"torch({showDir4 d})"
  | .repeater d => s!"rep({showDir4 d})"
  | .switch .floor => "lever(floor)"
  | .switch (.wall d) => s!"lever({showDir4 d})"

/-- Why a row fails: cells that are not settled and outputs that differ. -/
def explain (c : Certificate) (r : Row) : List String :=
  let w := c.world
  let st := c.state r
  let input := c.input r
  let cells := (c.box.cells.filter fun p => !cellSettled w st input p).map fun p =>
    let claim := match w p with
      | .dust => s!"level {st.level p}, target {dustTarget w st p}"
      | _ => s!"lit {st.lit p}"
    s!"unsettled {showPos p} {showBlock (w p)} ({claim})"
  let outs := (c.outputs.filter fun o => r.expect.lookup o.name != some (readOut w st o.pos)).map
    fun o => s!"output {o.name}@{showPos o.pos} {showBlock (w o.pos)} reads \
      {readOut w st o.pos}, expected {r.expect.lookup o.name}"
  cells ++ outs

structure Verdict where
  id : String
  status : String
  rows : Nat
  passed : Nat
  ms : Nat
  detail : List String := []

def judge (p : Parsed) (examples : Nat) : IO Verdict := do
  if !p.unsupported.isEmpty then
    return { id := p.id, status := "outside-fragment", rows := p.rowCount, passed := 0, ms := 0
             detail := p.unsupported }
  if !p.cert.inputsAreLevers then
    return { id := p.id, status := "fail", rows := p.rowCount, passed := 0, ms := 0
             detail := ["an input port is not a lever"] }
  let t0 ← IO.monoMsNow
  let mut passed := 0
  let mut detail : List String := []
  let mut shown := 0
  for r in p.cert.rows do
    if p.cert.checkRow r then passed := passed + 1
    else if shown < examples then
      shown := shown + 1
      let reasons := explain p.cert r
      detail := detail ++ [s!"row {r.label}:"] ++ (reasons.take 8).map ("    " ++ ·) ++
        (if reasons.length > 8 then [s!"    … {reasons.length - 8} more"] else [])
  let t1 ← IO.monoMsNow
  return { id := p.id, status := if passed == p.rowCount then "pass" else "fail",
           rows := p.rowCount, passed, ms := t1 - t0, detail }

/--
Negative control on the first row: flip each expected output, each claimed
torch/repeater/lever state, and move each dust level by one. Every mutant
contradicts the row's own cells, so a working checker rejects all of them.
Returns (mutants, rejected).
-/
def mutants (c : Certificate) : Nat × Nat := Id.run do
  let some r := c.rows.head? | return (0, 0)
  let mut total := 0
  let mut rejected := 0
  for o in c.outputs do
    let expect := r.expect.map fun (n, v) => if n == o.name then (n, !v) else (n, v)
    total := total + 1
    if !c.checkRow { r with expect } then rejected := rejected + 1
  for p in c.box.cells do
    match c.world p with
    | .torch _ | .repeater _ | .switch _ =>
      let i := c.box.index p
      total := total + 1
      if !c.checkRow { r with lit := r.lit.set! i (!r.lit[i]!) } then rejected := rejected + 1
    | .dust =>
      let i := c.box.index p
      let l := r.level[i]!
      for l' in (if l == 0 then [1] else [l - 1, l + 1]) do
        total := total + 1
        if !c.checkRow { r with level := r.level.set! i l' } then rejected := rejected + 1
    | _ => pure ()
  return (total, rejected)

def outputKinds (c : Certificate) : String :=
  let names := c.outputs.map fun o => match c.world o.pos with
    | .torch _ => "torch" | .repeater _ => "repeater" | .switch _ => "lever"
    | .dust => "dust" | .solid => "solid" | .air => "air"
  let uniq := names.foldl (fun acc k => if acc.contains k then acc else acc ++ [k]) []
  ",".intercalate (uniq.map fun k => s!"{k}:{(names.filter (· == k)).length}")

end RedstoneFormal.CertCheck

open RedstoneFormal.CertCheck in
def main (args : List String) : IO UInt32 := do
  -- `cert-check [DIR | FILE.json ...] [--examples N] [--mutants]`
  let doMutants := args.contains "--mutants"
  let args := args.filter (· != "--mutants")
  let rec parse : List String → List String × Nat
    | "--examples" :: n :: rest => let (d, _) := parse rest; (d, n.toNat?.getD 3)
    | d :: rest => let (ds, n) := parse rest; (d :: ds, n)
    | [] => ([], 3)
  let (targets, examples) := parse args
  let targets := if targets.isEmpty then ["../target/lean-cert"] else targets
  let mut files : Array System.FilePath := #[]
  for t in targets do
    let path : System.FilePath := t
    if ← path.isDir then
      for e in ← path.readDir do
        if e.path.extension == some "json" && e.fileName != "manifest.json" then
          files := files.push e.path
    else files := files.push path
  files := files.qsort (·.toString < ·.toString)
  if files.isEmpty then
    IO.eprintln "no certificates; run `cargo test --release --test lean_certificates` first"
    return 2
  let mut counts : List (String × Nat) := []
  let mut errors := 0
  let mut failures := 0
  let mut mutTotal := 0
  let mut mutRejected := 0
  for f in files do
    let t0 ← IO.monoMsNow
    let text ← IO.FS.readFile f
    match parseCertificate text with
    | .error e =>
      errors := errors + 1
      counts := ("error", (counts.lookup "error").getD 0 + 1) :: counts.filter (·.1 != "error")
      IO.println s!"error {f}: {e}"
    | .ok p =>
      let t1 ← IO.monoMsNow
      let v ← judge p examples
      if v.status == "fail" then failures := failures + 1
      let n := (counts.lookup v.status).getD 0
      counts := (v.status, n + 1) :: counts.filter (·.1 != v.status)
      IO.println s!"{v.status} {v.id} rows {v.passed}/{v.rows} parse {t1 - t0} ms check {v.ms} ms \
        box {p.cert.box.sx}x{p.cert.box.sy}x{p.cert.box.sz} \
        outputs {outputKinds p.cert} \
        rust-locked-rows {p.rustLocked} rust-burned-out-rows {p.rustBurnedOut}"
      for d in v.detail do IO.println s!"  {d}"
      if doMutants && v.status != "outside-fragment" then
        let (n, k) := mutants p.cert
        mutTotal := mutTotal + n
        mutRejected := mutRejected + k
        if k != n then IO.println s!"  mutants: only {k}/{n} rejected"
  IO.println "== summary =="
  for (k, v) in counts.reverse do IO.println s!"{k} {v}"
  if doMutants then IO.println s!"mutants rejected {mutRejected}/{mutTotal}"
  return if errors > 0 || failures > 0 then 1 else 0
