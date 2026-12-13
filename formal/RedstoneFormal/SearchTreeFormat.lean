import Lean.Data.Json
import RedstoneFormal.SearchCheckS3

/-!
# Reading search proof trees for the fast checker

`s3-search-tree/1` and `s2-search-tree/1` certificates as JSON (the format of
`docs/search_proof_trees.md` / `docs/search_driver.md`), and the compact binary form
`s3-search-tree-bin/1` written by Rust `spec_search/s3_bin.rs` (LEB128 varints, zigzag
coordinates; layout in that file and `docs/search_driver.md` §8). Both produce the
instance, the budget, the lemma table and the root as `Core.T3`. Like the readers of
`search-check`, this translation is part of the trusted base.
-/

open Lean
open RedstoneFormal.Physics
open RedstoneFormal.Search
open RedstoneFormal.Search.Core

namespace RedstoneFormal.SearchTreeFormat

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


/-! ## The binary form (`s3-search-tree-bin/1`, written by Rust `spec_search/s3_bin.rs`) -/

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

def vgetGo (bs : ByteArray) (p acc mul : Nat) : Nat → Nat
  | 0 => acc
  | f + 1 =>
    let b := bs[p]!.toNat
    let acc := acc + (b % 128) * mul
    if b < 128 then acc else vgetGo bs (p + 1) acc (mul * 128) f

/-- The varint at `p` (bytes past the end read as 0). -/
@[inline] def vget (bs : ByteArray) (p : Nat) : Nat := vgetGo bs p 0 1 20

def vnextGo (bs : ByteArray) (p : Nat) : Nat → Nat
  | 0 => p
  | f + 1 => if bs[p]! < 128 then p + 1 else vnextGo bs (p + 1) f

/-- The position after the varint at `p`. -/
@[inline] def vnext (bs : ByteArray) (p : Nat) : Nat := vnextGo bs p 20

def parseBin (bs : ByteArray) : Except String (Instance × Nat × Nat × Array (List Nat × T3) × T3) := Id.run do
  unless bs.size ≥ 4 && bs[0]! == 83 && bs[1]! == 51 && bs[2]! == 84 && bs[3]! == 66 do
    return .error "not S3TB"
  let mut p := 4
  let mut bad := false
  -- A varint, advancing `p`.
  let ver := vget bs p; p := vnext bs p
  if ver != 1 then return .error s!"version {ver}"
  let sx := vget bs p; p := vnext bs p
  let sy := vget bs p; p := vnext bs p
  let sz := vget bs p; p := vnext bs p
  let n := vget bs p; p := vnext bs p
  let no := vget bs p; p := vnext bs p
  let mut outs : Array Nat := #[]
  for _ in [0:no] do
    outs := outs.push (vget bs p); p := vnext bs p
  let budget := vget bs p; p := vnext bs p
  let nn := vget bs p; p := vnext bs p
  if nn > bs.size then return .error "node count"
  let mut built : Array T3 := Array.mkEmpty nn
  for _ in [0:nn] do
    let tag := vget bs p; p := vnext bs p
    let k := built.size
    let node : T3 ← do
      match tag with
      | 0 => let f := vget bs p; p := vnext bs p; pure (.leaf (.bound f))
      | 1 => let f := vget bs p; p := vnext bs p; pure (.quota f)
      | 2 => pure (.leaf .budget)
      | 3 => pure (.leaf .levers)
      | 4 => pure (.leaf .noOut)
      | 5 => pure (.leaf .dead)
      | 6 =>
        let o := vget bs p; p := vnext bs p
        let x := vget bs p; p := vnext bs p
        let y := vget bs p; p := vnext bs p
        pure (.leaf (.noTorch o x y))
      | 7 =>
        let x := vget bs p; p := vnext bs p
        let y := vget bs p; p := vnext bs p
        let z := vget bs p; p := vnext bs p
        pure (.leaf (.empty ⟨zigzag x, zigzag y, zigzag z⟩))
      | 8 =>
        let c := vget bs p; p := vnext bs p
        if c ≥ k then bad := true
        pure (.fix built[c]!)
      | 9 => let i := vget bs p; p := vnext bs p; pure (.ref i)
      | 10 => let i := vget bs p; p := vnext bs p; pure (.mref i)
      | 11 =>
        let x := vget bs p; p := vnext bs p
        let y := vget bs p; p := vnext bs p
        let z := vget bs p; p := vnext bs p
        let m := vget bs p; p := vnext bs p
        let yes := vget bs p; p := vnext bs p
        let no := vget bs p; p := vnext bs p
        if yes ≥ k || no ≥ k then bad := true
        pure (.split ⟨zigzag x, zigzag y, zigzag z⟩ m built[yes]! built[no]!)
      | 12 =>
        let nh := vget bs p; p := vnext bs p
        let mut hs : Array Hint := #[]
        for _ in [0:nh] do
          let m := vget bs p; p := vnext bs p
          let nl := vget bs p; p := vnext bs p
          let mut ls : Array Nat := #[]
          for _ in [0:nl] do
            ls := ls.push (vget bs p); p := vnext bs p
          hs := hs.push (m, ls.toList)
        pure (.sem hs.toList)
      | _ =>
        bad := true
        pure (.leaf .dead)
    built := built.push node
    if bad || p > bs.size then return .error s!"malformed node {k}"
  let nl := vget bs p; p := vnext bs p
  if nl > bs.size then return .error "lemma count"
  let mut lemmas : Array (List Nat × T3) := Array.mkEmpty nl
  for _ in [0:nl] do
    let r := vget bs p; p := vnext bs p
    let nd := vget bs p; p := vnext bs p
    if r ≥ built.size || nd > bs.size then return .error "malformed lemma"
    let mut dom : Array Nat := Array.mkEmpty nd
    for _ in [0:nd] do
      dom := dom.push (vget bs p); p := vnext bs p
    lemmas := lemmas.push (dom.toList, built[r]!)
  let r := vget bs p; p := vnext bs p
  if r ≥ built.size then return .error "root"
  if p != bs.size then return .error s!"trailing or truncated data at {p} of {bs.size}"
  return .ok (⟨⟨sx, sy, sz⟩, n, outs.toList.map (maskFn n)⟩, budget, nn, lemmas, built[r]!)

/-! ## The S5 pre-order binary form (`s5-search-tree-bin/1`, Rust `spec_search/s5_bin.rs`)

Only the header is read here: the instance, the budget, the byte positions of the
lemmas and of the root. `Search.FastS5.checkFastS5` reads the trees in place and is
sound for any bytes and positions, so of this form only the header (instance and
budget) is trusted. -/

def parseBinS5 (bs : ByteArray) : Except String (Instance × Nat × Array Nat × Nat) := Id.run do
  unless bs.size ≥ 4 && bs[0]! == 83 && bs[1]! == 53 && bs[2]! == 84 && bs[3]! == 66 do
    return .error "not S5TB"
  let mut p := 4
  let ver := vget bs p; p := vnext bs p
  if ver != 1 then return .error s!"version {ver}"
  let sx := vget bs p; p := vnext bs p
  let sy := vget bs p; p := vnext bs p
  let sz := vget bs p; p := vnext bs p
  let n := vget bs p; p := vnext bs p
  let no := vget bs p; p := vnext bs p
  if no > bs.size then return .error "output count"
  let mut outs : Array Nat := #[]
  for _ in [0:no] do
    outs := outs.push (vget bs p); p := vnext bs p
  let budget := vget bs p; p := vnext bs p
  let nl := vget bs p; p := vnext bs p
  if nl > bs.size then return .error "lemma count"
  let mut rel : Array Nat := Array.mkEmpty nl
  for _ in [0:nl] do
    rel := rel.push (vget bs p); p := vnext bs p
  let root := vget bs p; p := vnext bs p
  if p > bs.size then return .error "truncated header"
  return .ok (⟨⟨sx, sy, sz⟩, n, outs.toList.map (maskFn n)⟩, budget, rel.map (· + p), root + p)

end RedstoneFormal.SearchTreeFormat
