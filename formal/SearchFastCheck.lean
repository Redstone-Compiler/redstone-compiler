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
  let m := 2 ^ n
  fun x => mask.testBit (x % m)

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
    let text ← IO.FS.readFile f
    match Json.parse text >>= parseAll with
    | .error e =>
      bad := bad + 1
      IO.println s!"REJECTED {f}: parse error: {e}"
    | .ok (I, b, nodes, lemmas, root) =>
      let t1 ← IO.monoMsNow
      if (← IO.getEnv "FAST_SPLIT").isSome then
        let qp := (quotaFuel, quotaPre I quotaFuel)
        let L := lemmas.map (·.1)
        let ta ← IO.monoMsNow
        let o1 := Fast.parAll (threads - 1) (List.range lemmas.size) (Fast.lemmaOk qp L I b lemmas)
        let tb ← IO.monoMsNow
        let o2 := Fast.chk qp L L.size I b par (baseList I.box).toArray root
        let tc ← IO.monoMsNow
        IO.println s!"  lemmas {o1} {tb - ta} ms, root {o2} {tc - tb} ms"
        let n := lemmas.size
        let f := Fast.lemmaOk qp L I b lemmas
        let td ← IO.monoMsNow
        let h1 := (List.range (n / 2)).all f
        let te ← IO.monoMsNow
        IO.println s!"  first half seq {h1} {te - td} ms"
        let tk1 ← IO.asTask (pure ((List.range (n / 2)).all f))
        let tk2 ← IO.asTask (pure (((List.range (n - n / 2)).map (· + n / 2)).all f))
        let r1 ← IO.wait tk1
        let r2 ← IO.wait tk2
        let tf ← IO.monoMsNow
        IO.println s!"  two IO tasks {r1.toBool} {r2.toBool} {tf - te} ms"
      let ok := Fast.checkFast I b lemmas root (threads - 1) par
      let t2 ← IO.monoMsNow
      if !ok then bad := bad + 1
      IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: budget {b}, {nodes} nodes, {lemmas.size} lemmas, parse {t1 - t0} ms, check {t2 - t1} ms ({threads} threads, par {par})"
  return if bad == 0 then 0 else 1

end RedstoneFormal.SearchFastCheck

def main (args : List String) : IO UInt32 := RedstoneFormal.SearchFastCheck.main args
