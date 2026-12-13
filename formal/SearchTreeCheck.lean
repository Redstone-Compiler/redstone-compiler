import Lean.Data.Json
import RedstoneFormal.SearchCheck
import RedstoneFormal.SearchCheckS1
import RedstoneFormal.SearchCheckS2
import RedstoneFormal.SearchCheckS3
import RedstoneFormal.SearchCheckS4
import RedstoneFormal.SearchCheckS5

/-!
# `lake exe search-check`: judge S0 search proof trees

Reads proof trees written by the Rust emitter
(`cargo test --release --no-default-features --lib local_placer::spec_search::fast_opt_s0`, into
`target/search-trees/*.json`; format in `docs/search_proof_trees.md`), builds a
`RedstoneFormal.Search.Tree` and an `Instance` from each and runs
`Search.check` (format `s0-search-tree/1`) or `Search.Core.checkS1` (format
`s1-search-tree/1`, `docs/exact_core_aeneas.md`). By `Search.check_sound` /
`Search.Core.checkS1_sound`, a VERIFIED tree shows that no layout
realizing the instance has at most `budget` blocks. This file (JSON → `Tree`,
masks → output functions) is part of the trusted base.

Nodes are listed children first; a node refers to earlier nodes by index and the
last node is the root, so shared subtrees are written once.
-/

open Lean
open RedstoneFormal.Physics
open RedstoneFormal.Search

namespace RedstoneFormal.SearchTreeCheck

def parsePos (j : Json) : Except String Pos := do
  match (← j.getArr?).toList with
  | [x, y, z] => return ⟨← x.getInt?, ← y.getInt?, ← z.getInt?⟩
  | _ => throw "a cell has three coordinates"

def nat (j : Json) (k : String) : Except String Nat := do (← j.getObjVal? k).getNat?

def child (built : Array Tree) (j : Json) (k : String) : Except String Tree := do
  let i ← nat j k
  if h : i < built.size then return built[i] else throw s!"node refers forward to {i}"

def propIndex (name : String) : Except String Nat :=
  match props.findIdx? (·.name == name) with
  | some i => pure i
  | none => throw s!"unknown propagator {name}"

def parseNode (built : Array Tree) (j : Json) : Except String Tree := do
  if let .ok leaf := j.getObjValAs? String "leaf" then
    match leaf with
    | "bound" => return .bound (← nat j "fuel")
    | "budget" => return .budget
    | "levers" => return .levers
    | "noOut" => return .noOut
    | "noTorch" => return .noTorch (← nat j "out") (← nat j "x") (← nat j "y")
    | "empty" => return .empty (← parsePos (← j.getObjVal? "cell"))
    | "dead" => return .dead
    | l => throw s!"unknown leaf {l}"
  else if (j.getObjVal? "fix").isOk then
    return .fix (← child built j "fix")
  else if let .ok name := j.getObjValAs? String "prop" then
    return .prop (← propIndex name) (← parsePos (← j.getObjVal? "cell")) (← child built j "then")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child built j "yes") (← child built j "no")
  else throw "a node is a leaf, a prop or a split"

/-- An S2 node (`s2-search-tree/1`, `docs/search_driver.md`). -/
def parseNode2 (built : Array Core.T2) (j : Json) : Except String Core.T2 := do
  let child2 (k : String) : Except String Core.T2 := do
    let i ← nat j k
    if h : i < built.size then return built[i] else throw s!"node refers forward to {i}"
  if let .ok leaf := j.getObjValAs? String "leaf" then
    match leaf with
    | "quota" => return .quota (← nat j "fuel")
    | _ => return .leaf (← parseNode #[] j)
  else if (j.getObjVal? "fix").isOk then
    return .fix (← child2 "fix")
  else if (j.getObjVal? "ref").isOk then
    return .ref (← nat j "ref")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child2 "yes") (← child2 "no")
  else throw "an S2 node is a leaf, fix, ref or split"

/-- An output given as a truth-table mask over the `2 ^ n` input cases. -/
def maskFn (n mask : Nat) : Nat → Bool := fun x => mask.testBit (x % 2 ^ n)

/-- An S2 certificate: lemmas and a root. -/
structure Problem2 where
  inst : Instance
  budget : Nat
  lemmas : List (List Nat × Core.T2)
  root : Core.T2
  nodes : Nat

def parseProblem2 (j : Json) (inst : Instance) (budget : Nat) : Except String Problem2 := do
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array Core.T2 := #[]
  for node in nodes do
    built := built.push (← parseNode2 built node)
  let get (i : Nat) : Except String Core.T2 :=
    if h : i < built.size then pure built[i] else throw s!"no node {i}"
  let mut lemmas : Array (List Nat × Core.T2) := #[]
  for l in ← (← j.getObjVal? "lemmas").getArr? do
    let dom ← (← (← l.getObjVal? "dom").getArr?).toList.mapM fun m => m.getNat?
    lemmas := lemmas.push (dom, ← get (← nat l "root"))
  return ⟨inst, budget, lemmas.toList, ← get (← nat j "root"), nodes.size⟩

/-- An S3 node (`s3-search-tree/1`, `docs/search_driver.md` §7): an S2 node or `sem`. -/
def parseNode3 (built : Array Core.T3) (j : Json) : Except String Core.T3 := do
  let child3 (k : String) : Except String Core.T3 := do
    let i ← nat j k
    if h : i < built.size then return built[i] else throw s!"node refers forward to {i}"
  if let .ok leaf := j.getObjValAs? String "leaf" then
    match leaf with
    | "quota" => return .quota (← nat j "fuel")
    | "sem" =>
      -- Optional state hints: `"states": [[litMask, [dust levels]], ...]`, one per lever vector.
      let hints ← match j.getObjVal? "states" with
        | .ok arr => (← arr.getArr?).toList.mapM fun (h : Json) => do
            match (← h.getArr?).toList with
            | [m, ls] => return ((← m.getNat?), ← (← ls.getArr?).toList.mapM fun (l : Json) => l.getNat?)
            | _ => throw "a state hint is [litMask, levels]"
        | .error _ => pure []
      return .sem hints
    | _ => return .leaf (← parseNode #[] j)
  else if (j.getObjVal? "fix").isOk then
    return .fix (← child3 "fix")
  else if (j.getObjVal? "ref").isOk then
    return .ref (← nat j "ref")
  else if (j.getObjVal? "mref").isOk then
    return .mref (← nat j "mref")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child3 "yes") (← child3 "no")
  else throw "an S3 node is a leaf, fix, ref, mref or split"

/-- An S3 certificate: lemmas and a root. -/
structure Problem3 where
  inst : Instance
  budget : Nat
  lemmas : List (List Nat × Core.T3)
  root : Core.T3
  nodes : Nat

def parseProblem3 (j : Json) (inst : Instance) (budget : Nat) : Except String Problem3 := do
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array Core.T3 := #[]
  for node in nodes do
    built := built.push (← parseNode3 built node)
  let get (i : Nat) : Except String Core.T3 :=
    if h : i < built.size then pure built[i] else throw s!"no node {i}"
  let mut lemmas : Array (List Nat × Core.T3) := #[]
  for l in ← (← j.getObjVal? "lemmas").getArr? do
    let dom ← (← (← l.getObjVal? "dom").getArr?).toList.mapM fun m => m.getNat?
    lemmas := lemmas.push (dom, ← get (← nat l "root"))
  return ⟨inst, budget, lemmas.toList, ← get (← nat j "root"), nodes.size⟩

/-- State hints `"states": [[litMask, [dust levels]], ...]` (optional). -/
def parseHints (j : Json) : Except String (List Core.Hint) :=
  match j.getObjVal? "states" with
  | .ok arr => do
    (← arr.getArr?).toList.mapM fun (h : Json) => do
      match (← h.getArr?).toList with
      | [m, ls] => return ((← m.getNat?), ← (← ls.getArr?).toList.mapM fun (l : Json) => l.getNat?)
      | _ => throw "a state hint is [litMask, levels]"
  | .error _ => pure []

/-- An S4 node (`s4-search-tree/1`, `docs/search_driver.md` §8): an S3 node or `comp`. -/
def parseNode4 (built : Array Core.T4) (j : Json) : Except String Core.T4 := do
  let child4 (k : String) : Except String Core.T4 := do
    let i ← nat j k
    if h : i < built.size then return built[i] else throw s!"node refers forward to {i}"
  if let .ok leaf := j.getObjValAs? String "leaf" then
    match leaf with
    | "quota" => return .quota (← nat j "fuel")
    | "sem" => return .sem (← parseHints j)
    | "comp" => return .comp (← nat j "cells") (← parseHints j)
    | "reach" => return .reach
    | _ => return .leaf (← parseNode #[] j)
  else if (j.getObjVal? "fix").isOk then
    return .fix (← child4 "fix")
  else if (j.getObjVal? "ref").isOk then
    return .ref (← nat j "ref")
  else if (j.getObjVal? "mref").isOk then
    return .mref (← nat j "mref")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child4 "yes") (← child4 "no")
  else throw "an S4 node is a leaf, fix, ref, mref or split"

/-- An S4 certificate: lemmas and a root. -/
structure Problem4 where
  inst : Instance
  budget : Nat
  lemmas : List (List Nat × Core.T4)
  root : Core.T4
  nodes : Nat

def parseProblem4 (j : Json) (inst : Instance) (budget : Nat) : Except String Problem4 := do
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array Core.T4 := #[]
  for node in nodes do
    built := built.push (← parseNode4 built node)
  let get (i : Nat) : Except String Core.T4 :=
    if h : i < built.size then pure built[i] else throw s!"no node {i}"
  let mut lemmas : Array (List Nat × Core.T4) := #[]
  for l in ← (← j.getObjVal? "lemmas").getArr? do
    let dom ← (← (← l.getObjVal? "dom").getArr?).toList.mapM fun m => m.getNat?
    lemmas := lemmas.push (dom, ← get (← nat l "root"))
  return ⟨inst, budget, lemmas.toList, ← get (← nat j "root"), nodes.size⟩

/-- An exact-leaf state `[vector, [litMask, [dust levels]]]`. -/
def parseXState (j : Json) : Except String (Nat × Core.Hint) := do
  match (← (← j.getObjVal? "state").getArr?).toList with
  | [v, h] =>
    match (← h.getArr?).toList with
    | [m, ls] => return (← v.getNat?, (← m.getNat?), ← (← ls.getArr?).toList.mapM fun (l : Json) => l.getNat?)
    | _ => throw "a state hint is [litMask, levels]"
  | _ => throw "an exact state is [vector, hint]"

/-- An S5 node (`s5-search-tree/1`, `docs/search_driver.md` §9): an S4 node without
`mref`, or `xsem`, `xcomp`, `xdrv`. -/
def parseNode5 (built : Array Core.T5) (j : Json) : Except String Core.T5 := do
  let child5 (k : String) : Except String Core.T5 := do
    let i ← nat j k
    if h : i < built.size then return built[i] else throw s!"node refers forward to {i}"
  if let .ok leaf := j.getObjValAs? String "leaf" then
    match leaf with
    | "quota" => return .quota (← nat j "fuel")
    | "sem" => return .sem (← parseHints j)
    | "comp" => return .comp (← nat j "cells") (← parseHints j)
    | "reach" => return .reach
    | "xsem" => return .xsem (← parseXState j)
    | "xcomp" => return .xcomp (← nat j "cells") (← parseXState j)
    | "xdrv" =>
      let l ← parsePos (← j.getObjVal? "lever")
      let walks ← (← (← j.getObjVal? "walks").getArr?).toList.mapM fun (wk : Json) => do
        (← wk.getArr?).toList.mapM parsePos
      let at_ ← parsePos (← j.getObjVal? "at")
      let e ← match ← j.getObjValAs? String "end" with
        | "lever" => pure (Core.XEnd.lever at_)
        | "top" => pure (Core.XEnd.top at_)
        | "lev" => pure (Core.XEnd.lev at_)
        | x => throw s!"unknown drive end {x}"
      return .xdrv l walks e
    | _ => return .leaf (← parseNode #[] j)
  else if (j.getObjVal? "fix").isOk then
    return .fix (← child5 "fix")
  else if (j.getObjVal? "ref").isOk then
    return .ref (← nat j "ref")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child5 "yes") (← child5 "no")
  else throw "an S5 node is a leaf, fix, ref or split"

/-- An S5 certificate: lemmas and a root. -/
structure Problem5 where
  inst : Instance
  budget : Nat
  lemmas : List (List Nat × Core.T5)
  root : Core.T5
  nodes : Nat

def parseProblem5 (j : Json) (inst : Instance) (budget : Nat) : Except String Problem5 := do
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array Core.T5 := #[]
  for node in nodes do
    built := built.push (← parseNode5 built node)
  let get (i : Nat) : Except String Core.T5 :=
    if h : i < built.size then pure built[i] else throw s!"no node {i}"
  let mut lemmas : Array (List Nat × Core.T5) := #[]
  for l in ← (← j.getObjVal? "lemmas").getArr? do
    let dom ← (← (← l.getObjVal? "dom").getArr?).toList.mapM fun m => m.getNat?
    lemmas := lemmas.push (dom, ← get (← nat l "root"))
  return ⟨inst, budget, lemmas.toList, ← get (← nat j "root"), nodes.size⟩

structure Problem where
  /-- `s1-search-tree/1`: checked by `Core.checkS1` (cell lists, `fix`/`dead` nodes). -/
  s1 : Bool
  inst : Instance
  budget : Nat
  tree : Tree
  nodes : Nat

def parseProblem (text : String) : Except String Problem := do
  let j ← Json.parse text
  let s1 := match j.getObjValAs? String "format" with
    | .ok f => f == "s1-search-tree/1"
    | .error _ => false
  let box ← match (← (← j.getObjVal? "box").getArr?).toList with
    | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
    | _ => throw "box has three sizes"
  let n ← nat j "inputs"
  let outs ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun m => do
    return maskFn n (← m.getNat?)
  let budget ← nat j "budget"
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array Tree := #[]
  for node in nodes do
    built := built.push (← parseNode built node)
  match built.back? with
  | some t => return ⟨s1, ⟨box, n, outs⟩, budget, t, nodes.size⟩
  | none => throw "no nodes"

def main (args : List String) : IO UInt32 := do
  -- `search-check [DIR | FILE.json ...]`
  let targets := if args.isEmpty then ["../target/search-trees"] else args
  let mut files : Array System.FilePath := #[]
  for t in targets do
    let path : System.FilePath := t
    if ← path.isDir then
      for e in ← path.readDir do
        if e.path.extension == some "json" then files := files.push e.path
    else files := files.push path
  files := files.qsort (·.toString < ·.toString)
  if files.isEmpty then
    IO.eprintln "no trees; run `cargo test --release --no-default-features --lib local_placer::spec_search::fast_opt_s0` first"
    return 2
  let mut bad := 0
  for f in files do
    let text ← IO.FS.readFile f
    let t0 ← IO.monoMsNow
    if let .ok j := Json.parse text then
      if (match j.getObjValAs? String "format" with | .ok f => f == "s5-search-tree/1" | .error _ => false) then
        let r : Except String Problem5 := do
          let box ← match (← (← j.getObjVal? "box").getArr?).toList with
            | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
            | _ => throw "box has three sizes"
          let n ← nat j "inputs"
          let outs ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun (m : Json) => do
            return maskFn n (← m.getNat?)
          parseProblem5 j ⟨box, n, outs⟩ (← nat j "budget")
        match r with
        | .error e =>
          bad := bad + 1
          IO.println s!"REJECTED {f}: parse error: {e}"
        | .ok p =>
          let t1 ← IO.monoMsNow
          let ok := Core.checkS5 p.inst p.budget p.lemmas p.root
          let t2 ← IO.monoMsNow
          if !ok then bad := bad + 1
          -- `checkS5_sound`: no exact (`DustExact`) layout within the budget.
          IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: exact, budget {p.budget}, {p.nodes} nodes, {p.lemmas.length} lemmas, parse {t1 - t0} ms, check {t2 - t1} ms"
        continue
      if (match j.getObjValAs? String "format" with | .ok f => f == "s4-search-tree/1" | .error _ => false) then
        let r : Except String Problem4 := do
          let box ← match (← (← j.getObjVal? "box").getArr?).toList with
            | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
            | _ => throw "box has three sizes"
          let n ← nat j "inputs"
          let outs ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun (m : Json) => do
            return maskFn n (← m.getNat?)
          parseProblem4 j ⟨box, n, outs⟩ (← nat j "budget")
        match r with
        | .error e =>
          bad := bad + 1
          IO.println s!"REJECTED {f}: parse error: {e}"
        | .ok p =>
          let t1 ← IO.monoMsNow
          let ok := Core.checkS4 p.inst p.budget p.lemmas p.root
          let t2 ← IO.monoMsNow
          if !ok then bad := bad + 1
          IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: budget {p.budget}, {p.nodes} nodes, {p.lemmas.length} lemmas, parse {t1 - t0} ms, check {t2 - t1} ms"
        continue
      if (match j.getObjValAs? String "format" with | .ok f => f == "s3-search-tree/1" | .error _ => false) then
        let r : Except String Problem3 := do
          let box ← match (← (← j.getObjVal? "box").getArr?).toList with
            | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
            | _ => throw "box has three sizes"
          let n ← nat j "inputs"
          let outs ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun (m : Json) => do
            return maskFn n (← m.getNat?)
          parseProblem3 j ⟨box, n, outs⟩ (← nat j "budget")
        match r with
        | .error e =>
          bad := bad + 1
          IO.println s!"REJECTED {f}: parse error: {e}"
        | .ok p =>
          let t1 ← IO.monoMsNow
          let ok := Core.checkS3 p.inst p.budget p.lemmas p.root
          let t2 ← IO.monoMsNow
          if !ok then bad := bad + 1
          IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: budget {p.budget}, {p.nodes} nodes, {p.lemmas.length} lemmas, parse {t1 - t0} ms, check {t2 - t1} ms"
        continue
      if (match j.getObjValAs? String "format" with | .ok f => f == "s2-search-tree/1" | .error _ => false) then
        let r : Except String Problem2 := do
          let box ← match (← (← j.getObjVal? "box").getArr?).toList with
            | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
            | _ => throw "box has three sizes"
          let n ← nat j "inputs"
          let outs ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun (m : Json) => do
            return maskFn n (← m.getNat?)
          parseProblem2 j ⟨box, n, outs⟩ (← nat j "budget")
        match r with
        | .error e =>
          bad := bad + 1
          IO.println s!"REJECTED {f}: parse error: {e}"
        | .ok p =>
          let t1 ← IO.monoMsNow
          let ok := Core.checkS2 p.inst p.budget p.lemmas p.root
          let t2 ← IO.monoMsNow
          if !ok then bad := bad + 1
          IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: budget {p.budget}, {p.nodes} nodes, {p.lemmas.length} lemmas, parse {t1 - t0} ms, check {t2 - t1} ms"
        continue
    match parseProblem text with
    | .error e =>
      bad := bad + 1
      IO.println s!"REJECTED {f}: parse error: {e}"
    | .ok p =>
      let t1 ← IO.monoMsNow
      let ok := if p.s1 then Core.checkS1 p.inst p.budget p.tree else check p.inst p.budget p.tree
      let t2 ← IO.monoMsNow
      if !ok then bad := bad + 1
      IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: budget {p.budget}, {p.nodes} nodes ({p.tree.size} expanded), parse {t1 - t0} ms, check {t2 - t1} ms"
  return if bad == 0 then 0 else 1

end RedstoneFormal.SearchTreeCheck

def main (args : List String) : IO UInt32 := RedstoneFormal.SearchTreeCheck.main args
