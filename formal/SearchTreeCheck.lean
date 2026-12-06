import Lean.Data.Json
import RedstoneFormal.SearchCheck

/-!
# `lake exe search-check`: judge S0 search proof trees

Reads proof trees written by the Rust emitter
(`cargo test --release --lib local_placer::exact::fast_opt_s0`, into
`target/search-trees/*.json`; format in `docs/search_proof_trees.md`), builds a
`RedstoneFormal.Search.Tree` and an `Instance` from each and runs
`Search.check`. By `Search.check_sound`, a VERIFIED tree shows that no layout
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
    | l => throw s!"unknown leaf {l}"
  else if let .ok name := j.getObjValAs? String "prop" then
    return .prop (← propIndex name) (← parsePos (← j.getObjVal? "cell")) (← child built j "then")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child built j "yes") (← child built j "no")
  else throw "a node is a leaf, a prop or a split"

/-- An output given as a truth-table mask over the `2 ^ n` input cases. -/
def maskFn (n mask : Nat) : Nat → Bool := fun x => mask.testBit (x % 2 ^ n)

structure Problem where
  inst : Instance
  budget : Nat
  tree : Tree
  nodes : Nat

def parseProblem (text : String) : Except String Problem := do
  let j ← Json.parse text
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
  | some t => return ⟨⟨box, n, outs⟩, budget, t, nodes.size⟩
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
    IO.eprintln "no trees; run `cargo test --release --lib local_placer::exact::fast_opt_s0` first"
    return 2
  let mut bad := 0
  for f in files do
    let text ← IO.FS.readFile f
    let t0 ← IO.monoMsNow
    match parseProblem text with
    | .error e =>
      bad := bad + 1
      IO.println s!"REJECTED {f}: parse error: {e}"
    | .ok p =>
      let t1 ← IO.monoMsNow
      let ok := check p.inst p.budget p.tree
      let t2 ← IO.monoMsNow
      if !ok then bad := bad + 1
      IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: budget {p.budget}, {p.nodes} nodes ({p.tree.size} expanded), parse {t1 - t0} ms, check {t2 - t1} ms"
  return if bad == 0 then 0 else 1

end RedstoneFormal.SearchTreeCheck

def main (args : List String) : IO UInt32 := RedstoneFormal.SearchTreeCheck.main args
