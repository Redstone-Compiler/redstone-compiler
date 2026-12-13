import Lean.Data.Json
import RedstoneFormal.Domain.GeoCert

/-!
# `lake exe geo-cert-check`: judge class-network bound certificates (track G-cert)

Reads `geo-cert/1` files written by `geo_cert.rs`
(`cargo test --release --no-default-features --lib geo_cert::tests::geo_cert_emit -- --ignored`, into
`target/geo-cert/*.json`), builds an `Inst` and a `Tree` and runs
`GeoCert.checkCertFast` (equal to `checkCert` by `checkCertFast_eq`; it shares work
and looks obligations up in a table built from the file's atom list). By
`GeoCert.checkFast_sound`, a VERIFIED file shows that every
`ClassNet` of the instance has `levers + cost ≥ bound`; `GeoCertBound.lean` turns that
into a block lower bound. This file (JSON → `Inst`, `Tree`) is part of the trusted
base, as is the claim that the file's instance is the one meant
(`docs/geometric_network_bound.md` 11절).

Tree nodes are listed children first; a node refers to earlier nodes by index and the
last node is the root. Leaves and splits name atoms (abstract nodes `[kind, class, strong]` and lever
attachments `["A", lever, s, h]`) by index into `table`.
-/

open Lean
open RedstoneFormal.Domain.Net
open RedstoneFormal.Domain.GeoCert

namespace RedstoneFormal.GeoCertCheck

def nat (j : Json) (k : String) : Except String Nat := do (← j.getObjVal? k).getNat?

def natList (j : Json) (k : String) : Except String (List Nat) := do
  (← (← j.getObjVal? k).getArr?).toList.mapM fun x => x.getNat?

def parseAtom (j : Json) : Except String Atom := do
  match (← j.getArr?).toList with
  | [k, c, h] =>
    let c ← c.getNat?
    let h ← h.getNat?
    match ← k.getStr? with
    | "T" => return .node (.T c)
    | "S" => return .node (.S c h)
    | "D" => return .node (.D c)
    | "R" => return .node (.R c)
    | s => throw s!"unknown node kind {s}"
  | [k, i, s, h] =>
    if (← k.getStr?) != "A" then throw "a four-field atom is an attachment [\"A\", lever, s, h]"
    return .att (← i.getNat?) (.S (← s.getNat?) (← h.getNat?))
  | _ => throw "an atom is [kind, class, strong] or [\"A\", lever, s, h]"

structure Cert where
  name : String
  table : List Atom
  inst : Inst
  bound : Nat
  tree : Tree
  nodes : Nat
  leaves : Nat

def parseCert (text : String) : Except String Cert := do
  let j ← Json.parse text
  let fmt ← j.getObjValAs? String "format"
  if fmt != "geo-cert/1" then throw s!"unknown format {fmt}"
  let inst : Inst := {
    N := ← nat j "N"
    inputs := ← natList j "inputs"
    outputs := ← natList j "outputs"
    merged := ← j.getObjValAs? Bool "merged"
    vocab := ← natList j "vocab" }
  let table ← (← (← j.getObjVal? "table").getArr?).mapM parseAtom
  let node (i : Nat) : Except String Atom :=
    if h : i < table.size then pure table[i] else throw s!"no table entry {i}"
  let nodes ← (← j.getObjVal? "tree").getArr?
  let mut built : Array Tree := #[]
  let mut leaves := 0
  for n in nodes do
    if let .ok cls := n.getObjVal? "leaf" then
      let cls ← (← cls.getArr?).toList.mapM fun c => do
        (← c.getArr?).toList.mapM fun i => do node (← i.getNat?)
      built := built.push (.leaf cls)
      leaves := leaves + 1
    else
      let x ← node (← nat n "split")
      let y ← nat n "yes"
      let z ← nat n "no"
      if hy : y < built.size then
        if hz : z < built.size then
          built := built.push (.split x built[y] built[z])
        else throw s!"node refers forward to {z}"
      else throw s!"node refers forward to {y}"
  match built.back? with
  | some t => return ⟨← j.getObjValAs? String "name", table.toList, inst, ← nat j "bound", t, nodes.size, leaves⟩
  | none => throw "no tree nodes"

/-- Diagnostics only (not part of the verdict): the first failing check on the path. -/
partial def findBad (I : Inst) (b : Nat) : List Atom → List Atom → Tree → Option String
  | pos, neg, .leaf cls =>
    if leafOk I b pos neg cls then none
    else
      let bad := cls.filter fun c => !valid I pos neg c
      some s!"leaf pos={repr pos} neg={repr neg} cls={repr cls} invalid={repr bad}"
  | pos, neg, .split x y n =>
    if decide (x ∈ pos) then some s!"split on present {repr x}"
    else match findBad I b (x :: pos) neg y with
      | some e => some e
      | none => findBad I b pos (x :: neg) n

end RedstoneFormal.GeoCertCheck

open RedstoneFormal.GeoCertCheck in
def main (args : List String) : IO UInt32 := do
  -- `geo-cert-check [DIR | FILE.json ...]`
  let targets := if args.isEmpty then ["../target/geo-cert"] else args
  let mut files : Array System.FilePath := #[]
  for t in targets do
    let path : System.FilePath := t
    if ← path.isDir then
      for e in ← path.readDir do
        if e.path.extension == some "json" then files := files.push e.path
    else files := files.push path
  files := files.qsort (·.toString < ·.toString)
  if files.isEmpty then
    IO.eprintln "no certificates; run `cargo test --release --no-default-features --lib geo_cert::tests::geo_cert_emit -- --ignored` first"
    return 2
  let mut bad := 0
  for f in files do
    let text ← IO.FS.readFile f
    let t0 ← IO.monoMsNow
    match parseCert text with
    | .error e =>
      IO.println s!"{f}: PARSE ERROR {e}"
      bad := bad + 1
    | .ok c =>
      let t1 ← IO.monoMsNow
      let ok := checkCertFast c.inst c.bound c.table c.tree
      let t2 ← IO.monoMsNow
      let verdict := if ok then "VERIFIED" else "REJECTED"
      IO.println s!"{c.name}: {verdict} bound={c.bound} nodes={c.nodes} leaves={c.leaves} bytes={text.utf8ByteSize} parse={t1 - t0}ms check={t2 - t1}ms"
      if !ok then
        bad := bad + 1
        if let some e := findBad c.inst c.bound [] [] c.tree then
          IO.println s!"  first failure: {e}"
  return if bad == 0 then 0 else 1
