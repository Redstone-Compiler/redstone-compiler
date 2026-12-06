import Lean.Data.Json
import RedstoneFormal.SearchCheckFast

/-!
# `lake exe search-check-fast`: the fast S3 certificate checker

Reads `s3-search-tree/1` certificates (JSON, as `search-check`) and runs
`Search.Fast.checkFast` (`checkFast_sound`: VERIFIED ⇒ `NoLayoutWithin I b`). The
JSON → tree translation is part of the trusted base, as in `search-check`.

`search-check-fast [-t THREADS] [-p PAR] FILE.json ...`: lemmas in `THREADS` tasks
(default 8), root splits parallel down to depth `PAR` (default 6).
-/

open Lean
open RedstoneFormal.Physics
open RedstoneFormal.Search
open RedstoneFormal.Search.Core

namespace RedstoneFormal.SearchFastCheck

def parsePos (j : Json) : Except String Pos := do
  match (← j.getArr?).toList with
  | [x, y, z] => return ⟨← x.getInt?, ← y.getInt?, ← z.getInt?⟩
  | _ => throw "a cell has three coordinates"

def nat (j : Json) (k : String) : Except String Nat := do (← j.getObjVal? k).getNat?

def parseLeaf (j : Json) (leaf : String) : Except String Tree := do
  match leaf with
  | "bound" => return .bound (← nat j "fuel")
  | "budget" => return .budget
  | "levers" => return .levers
  | "noOut" => return .noOut
  | "noTorch" => return .noTorch (← nat j "out") (← nat j "x") (← nat j "y")
  | "empty" => return .empty (← parsePos (← j.getObjVal? "cell"))
  | "dead" => return .dead
  | l => throw s!"unknown leaf {l}"

def parseNode3 (built : Array T3) (j : Json) : Except String T3 := do
  let child3 (k : String) : Except String T3 := do
    let i ← nat j k
    if h : i < built.size then return built[i] else throw s!"node refers forward to {i}"
  if let .ok leaf := j.getObjValAs? String "leaf" then
    match leaf with
    | "quota" => return .quota (← nat j "fuel")
    | "sem" =>
      let hints ← match j.getObjVal? "states" with
        | .ok arr => (← arr.getArr?).toList.mapM fun (h : Json) => do
            match (← h.getArr?).toList with
            | [m, ls] => return ((← m.getNat?), ← (← ls.getArr?).toList.mapM fun (l : Json) => l.getNat?)
            | _ => throw "a state hint is [litMask, levels]"
        | .error _ => pure []
      return .sem hints
    | l => return .leaf (← parseLeaf j l)
  else if (j.getObjVal? "fix").isOk then
    return .fix (← child3 "fix")
  else if (j.getObjVal? "ref").isOk then
    return .ref (← nat j "ref")
  else if (j.getObjVal? "mref").isOk then
    return .mref (← nat j "mref")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child3 "yes") (← child3 "no")
  else throw "an S3 node is a leaf, fix, ref, mref or split"

def maskFn (n mask : Nat) : Nat → Bool :=
  -- Literal moduli for small `n` (a compiled `2 ^ n` allocates through GMP on every call).
  match n with
  | 0 => fun x => mask.testBit (x % 1)
  | 1 => fun x => mask.testBit (x % 2)
  | 2 => fun x => mask.testBit (x % 4)
  | 3 => fun x => mask.testBit (x % 8)
  | 4 => fun x => mask.testBit (x % 16)
  | _ => fun x => mask.testBit (x % 2 ^ n)

def parseAll (j : Json) : Except String (Instance × Nat × Nat × Array (List Nat × T3) × T3) := do
  let box ← match (← (← j.getObjVal? "box").getArr?).toList with
    | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
    | _ => throw "box"
  let n ← nat j "inputs"
  let outs ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun (m : Json) => do
    return maskFn n (← m.getNat?)
  let b ← nat j "budget"
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array T3 := #[]
  for node in nodes do
    built := built.push (← parseNode3 built node)
  let mut lemmas : Array (List Nat × T3) := #[]
  for l in ← (← j.getObjVal? "lemmas").getArr? do
    let dom ← (← (← l.getObjVal? "dom").getArr?).toList.mapM fun m => m.getNat?
    lemmas := lemmas.push (dom, built[← nat l "root"]!)
  return (⟨box, n, outs⟩, b, nodes.size, lemmas, built[← nat j "root"]!)


/-! ## The binary form (`s3-search-tree-bin/1`, written by Rust `exact/s3_bin.rs`) -/

/-- An unsigned LEB128 varint at `p`: the value and the next position. -/
def varint (bs : ByteArray) (p : Nat) : Except String (Nat × Nat) := Id.run do
  let mut p := p
  let mut acc := 0
  let mut mul := 1
  for _ in [0:20] do
    if h : p < bs.size then
      let b := bs[p].toNat
      acc := acc + (b % 128) * mul
      mul := mul * 128
      p := p + 1
      if b < 128 then return .ok (acc, p)
    else return .error "truncated"
  return .error "varint too long"

def zigzag (v : Nat) : Int := if v % 2 == 0 then (v / 2 : Nat) else -(((v + 1) / 2 : Nat) : Int)

/-- Read `k` varints. -/
def varints (bs : ByteArray) (p k : Nat) : Except String (List Nat × Nat) := do
  let mut p := p
  let mut out : Array Nat := Array.mkEmpty k
  for _ in [0:k] do
    let (v, q) ← varint bs p
    out := out.push v
    p := q
  return (out.toList, p)

def binNode (bs : ByteArray) (built : Array T3) (p : Nat) : Except String (T3 × Nat) := do
  let (tag, p) ← varint bs p
  let child (i : Nat) : Except String T3 :=
    if h : i < built.size then pure built[i] else throw s!"node refers forward to {i}"
  match tag with
  | 0 => let (f, p) ← varint bs p; return (.leaf (.bound f), p)
  | 1 => let (f, p) ← varint bs p; return (.quota f, p)
  | 2 => return (.leaf .budget, p)
  | 3 => return (.leaf .levers, p)
  | 4 => return (.leaf .noOut, p)
  | 5 => return (.leaf .dead, p)
  | 6 =>
    let (vs, p) ← varints bs p 3
    match vs with
    | [o, x, y] => return (.leaf (.noTorch o x y), p)
    | _ => throw "noTorch"
  | 7 =>
    let (vs, p) ← varints bs p 3
    match vs with
    | [x, y, z] => return (.leaf (.empty ⟨zigzag x, zigzag y, zigzag z⟩), p)
    | _ => throw "empty"
  | 8 => let (c, p) ← varint bs p; return (.fix (← child c), p)
  | 9 => let (i, p) ← varint bs p; return (.ref i, p)
  | 10 => let (i, p) ← varint bs p; return (.mref i, p)
  | 11 =>
    let (vs, p) ← varints bs p 6
    match vs with
    | [x, y, z, m, yes, no] => return (.split ⟨zigzag x, zigzag y, zigzag z⟩ m (← child yes) (← child no), p)
    | _ => throw "split"
  | 12 =>
    let (k, p) ← varint bs p
    let mut p := p
    let mut hs : Array Hint := Array.mkEmpty k
    for _ in [0:k] do
      let (m, q) ← varint bs p
      let (nl, q) ← varint bs q
      let (ls, q) ← varints bs q nl
      hs := hs.push (m, ls)
      p := q
    return (.sem hs.toList, p)
  | t => throw s!"unknown node tag {t}"

def parseBin (bs : ByteArray) : Except String (Instance × Nat × Nat × Array (List Nat × T3) × T3) := do
  unless bs.size ≥ 4 && bs[0]! == 83 && bs[1]! == 51 && bs[2]! == 84 && bs[3]! == 66 do
    throw "not S3TB"
  let (ver, p) ← varint bs 4
  unless ver == 1 do throw s!"version {ver}"
  let (hd, p) ← varints bs p 4
  let (sx, sy, sz, n) ← match hd with
    | [a, b, c, d] => pure (a, b, c, d)
    | _ => throw "header"
  let (no, p) ← varint bs p
  let (outs, p) ← varints bs p no
  let (budget, p) ← varint bs p
  let (nn, p) ← varint bs p
  let mut p := p
  let mut built : Array T3 := Array.mkEmpty nn
  for _ in [0:nn] do
    let (t, q) ← binNode bs built p
    built := built.push t
    p := q
  let (nl, q) ← varint bs p
  p := q
  let mut lemmas : Array (List Nat × T3) := Array.mkEmpty nl
  for _ in [0:nl] do
    let (r, q) ← varint bs p
    let (nd, q) ← varint bs q
    let (dom, q) ← varints bs q nd
    lemmas := lemmas.push (dom, ← (if h : r < built.size then pure built[r] else throw "lemma root"))
    p := q
  let (r, _) ← varint bs p
  let root ← if h : r < built.size then pure built[r] else throw "root"
  return (⟨⟨sx, sy, sz⟩, n, outs.map (maskFn n)⟩, budget, nn, lemmas, root)

def main (args : List String) : IO UInt32 := do
  let rec opts : List String → Nat → Nat → List String → Nat × Nat × List String
    | "-t" :: v :: r, _, p, fs => opts r v.toNat! p fs
    | "-p" :: v :: r, t, _, fs => opts r t v.toNat! fs
    | f :: r, t, p, fs => opts r t p (fs ++ [f])
    | [], t, p, fs => (t, p, fs)
  let (threads, par, files) := opts args 8 6 []
  let mut bad := 0
  for f in files do
    let t0 ← IO.monoMsNow
    let parsed ← if f.endsWith ".s3b" then
        pure (parseBin (← IO.FS.readBinFile f))
      else
        pure (Json.parse (← IO.FS.readFile f) >>= parseAll)
    match parsed with
    | .error e =>
      bad := bad + 1
      IO.println s!"REJECTED {f}: parse error: {e}"
    | .ok (I, b, nodes, lemmas, root) =>
      let t1 ← IO.monoMsNow
      let ok := Fast.checkFast I b lemmas root (threads - 1) par
      let t2 ← IO.monoMsNow
      if !ok then bad := bad + 1
      IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: budget {b}, {nodes} nodes, {lemmas.size} lemmas, parse {t1 - t0} ms, check {t2 - t1} ms ({threads} threads, par {par})"
  return if bad == 0 then 0 else 1

end RedstoneFormal.SearchFastCheck

def main (args : List String) : IO UInt32 := RedstoneFormal.SearchFastCheck.main args
