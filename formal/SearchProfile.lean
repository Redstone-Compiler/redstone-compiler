import Lean.Data.Json
import RedstoneFormal.SearchCheckS3

/-!
# `lake exe search-profile`: where the S3 checker spends its time

Walks an `s3-search-tree/1` certificate exactly like `Core.checkT3` but in `IO`,
timing every node kind (and the parts of the semantic leaf). Measurement only; not
part of any trusted base.
-/

open Lean
open RedstoneFormal.Physics
open RedstoneFormal.Search
open RedstoneFormal.Search.Core

namespace RedstoneFormal.SearchProfile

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

def maskFn (n mask : Nat) : Nat → Bool := fun x => mask.testBit (x % 2 ^ n)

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

structure Prof where
  n : Array Nat := Array.replicate 12 0
  t : Array Nat := Array.replicate 12 0

def names : Array String :=
  #["leaf", "quota", "sem", "fix(prop)", "split(narrow)", "ref", "mref",
    "sem.detOk", "sem.kindsArr", "sem.levRes", "sem.sigma", "sem.false"]

def Prof.add (p : Prof) (k dt : Nat) : Prof :=
  { n := p.n.modify k (· + 1), t := p.t.modify k (· + dt) }

/-- `checkT3`, timed. -/
partial def walk (qp : Nat × Nat × Nat) (L : Array (List Nat)) (I : Instance) (b : Nat)
    (a : List Nat) (t : T3) (pr : IO.Ref Prof) : IO Bool := do
  let tm {α : Type} (k : Nat) (f : Unit → α) : IO α := do
    let t0 ← IO.monoNanosNow
    let r := f ()
    let t1 ← IO.monoNanosNow
    pr.modify (·.add k (t1 - t0))
    return r
  match t with
  | .leaf t => tm 0 fun _ => checkL props I b a t
  | .quota fuel => tm 1 fun _ =>
      if fuel == qp.1 then quotaFast I b qp.2 (toDom I.box a) else quotaOk I b fuel (toDom I.box a)
  | .sem hints =>
    let d := toDom I.box a
    let ok1 ← tm 7 fun _ => detOk I b d
    let ks ← tm 8 fun _ => kindsArr I.box d
    let w := arrWorld I.box ks
    let L' := switches I.box w
    if L'.length != I.n then return ok1
    let res ← tm 9 fun _ => levRes I w L' hints
    let ok2 ← tm 10 fun _ => (tuples I.n L'.length).all (sigmaRefuted I w res)
    if !(ok1 && ok2) then pr.modify (·.add 11 0)
    return ok1 && ok2
  | .fix t =>
    let r ← tm 3 fun _ => propagate I.box.sx I.box.sy I.box.sz a (fixFuel a.length)
    if r.1 then return true
    walk qp L I b r.2 t pr
  | .split p m yes no =>
    let k := cellIdx I.box p
    let a1 ← tm 4 fun _ => narrow a k m
    let a2 ← tm 4 fun _ => narrow a k (allKinds ^^^ m)
    if !I.box.contains p then return false
    if !(← walk qp L I b a1 yes pr) then return false
    walk qp L I b a2 no pr
  | .ref i => tm 5 fun _ => match L[i]? with
    | some c => subL a c
    | none => false
  | .mref i => tm 6 fun _ => match L[i]? with
    | some c => subL (mirrorList I.box a) c
    | none => false

def main (args : List String) : IO UInt32 := do
  for f in args do
    let text ← IO.FS.readFile f
    let t0 ← IO.monoMsNow
    let j ← IO.ofExcept (Json.parse text)
    let t1 ← IO.monoMsNow
    let (I, b, nodesN, lemmas, root) ← IO.ofExcept (parseAll j)
    let t2 ← IO.monoMsNow
    IO.println s!"{f}: json {t1 - t0} ms, build {t2 - t1} ms, {nodesN} nodes, {lemmas.size} lemmas"
    let qp := (quotaFuel, quotaPre I quotaFuel)
    let pr ← IO.mkRef ({} : Prof)
    let mut acc : Array (List Nat) := #[]
    let mut ok := true
    for (c, t) in lemmas do
      if !(← walk qp acc I b c t pr) then ok := false
      acc := acc.push c
    if !(← walk qp acc I b (baseList I.box) root pr) then ok := false
    let t3 ← IO.monoMsNow
    IO.println s!"  walk {t3 - t2} ms, ok {ok}"
    let p ← pr.get
    for k in [0:names.size] do
      IO.println s!"  {names[k]!}: {p.n[k]!} calls, {p.t[k]! / 1000000} ms"
  return 0

end RedstoneFormal.SearchProfile

def main (args : List String) : IO UInt32 := RedstoneFormal.SearchProfile.main args
