import Lean.Data.Json
import RedstoneFormal.TreeLibraryPhi
import RedstoneFormal.Dimacs

/-!
# `lake exe opt-check`: check certified-optimum library entries

Reads optimality certificates of the library (`docs/certified_optimum_library.md`
§8, format `redstone-compiler.opt-cert.v1`, written by `exact/library.rs`) and
judges them. Two kinds:

* `"kind": "search-tree"`: the canonical instance as truth tables (`box`, `inputs`,
  `outputs`), the optimum `cost`, the witness layout (`witness`: `[x, y, z, kindIdx]`
  per non-air cell) and an S2/S3 proof tree for budget `cost − 1` (`tree`, the
  `s2-search-tree/1` / `s3-search-tree/1` object of `docs/search_driver.md`; S2 trees
  are read as S3 trees, whose checker handles every S2 node). The check is
  `Search.Lib.treeEntryOk3`; by `treeEntry3_sound`, VERIFIED means the cost is the
  optimum of `Search.Realizes` and the witness realizes it. With
  `--query MASKS --sigma S --tau T` (comma lists) it also checks that the query's
  masks are the canonical ones read through `σ` with inverse `τ`
  (`ttQueryOk3`, `ttQuery3_sound`).
  When the witness also passes the Φ witness check (`Search.LibPhi.phiWitOk`, mode
  from the entry's `key`: `phi={}` is default dust, `lazy_dust_merge` merged dust;
  `--phi default|merged|off` overrides) and the budget is at most 15, the line adds
  `Φ-optimal (mode m)`: by `phiOptL_of_treeEntry` / `phiQueryOk3_sound` (track L2b,
  `docs/certified_optimum_library.md` §9) the cost is then also the optimum of the
  Lean Φ of that mode (Rust's default `rank_levels = stage_levels = 24`) over every
  Φ solution with no given cells and a gate-acyclic world. Otherwise it adds
  `physical optimum only` and the reason.
* `"kind": "lrat"`: `cnf` and `lrat` paths (relative to the file); runs Lean's
  verified `LRAT.check` as `lrat-check` does (`OptCert.cnf_unsat_of_check`).

Trusted: this file's JSON → `Instance`/`T3` conversion (it mirrors
`SearchTreeCheck.lean`), the DIMACS and LRAT text parsers, and the compiled code.
Exit code 0 when every certificate is VERIFIED.
-/

open Lean
open RedstoneFormal.Physics RedstoneFormal.Search RedstoneFormal.Search.Core RedstoneFormal.Search.Lib
open RedstoneFormal.Search.LibPhi
open Std.Sat Std.Tactic.BVDecide

namespace RedstoneFormal.OptCheck

def parsePos (j : Json) : Except String Pos := do
  match (← j.getArr?).toList with
  | [x, y, z] => return ⟨← x.getInt?, ← y.getInt?, ← z.getInt?⟩
  | _ => throw "a cell has three coordinates"

def nat (j : Json) (k : String) : Except String Nat := do (← j.getObjVal? k).getNat?

def propIndex (name : String) : Except String Nat :=
  match props.findIdx? (·.name == name) with
  | some i => pure i
  | none => throw s!"unknown propagator {name}"

/-- An S0/S1 leaf (as `SearchTreeCheck.parseNode` on a leaf object). -/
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

/-- An S2/S3 node (as `SearchTreeCheck.parseNode3`). -/
def parseNode3 (built : Array T3) (j : Json) : Except String T3 := do
  let child (k : String) : Except String T3 := do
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
    return .fix (← child "fix")
  else if (j.getObjVal? "ref").isOk then
    return .ref (← nat j "ref")
  else if (j.getObjVal? "mref").isOk then
    return .mref (← nat j "mref")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child "yes") (← child "no")
  else throw "a tree node is a leaf, fix, ref, mref or split"

/-- A tree object: budget, lemmas and root. -/
def parseTree (j : Json) : Except String (Nat × List (List Nat × T3) × T3 × Nat) := do
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array T3 := #[]
  for node in nodes do
    built := built.push (← parseNode3 built node)
  let get (i : Nat) : Except String T3 :=
    if h : i < built.size then pure built[i] else throw s!"no node {i}"
  let mut lemmas : Array (List Nat × T3) := #[]
  if let .ok ls := j.getObjVal? "lemmas" then
    for l in ← ls.getArr? do
      let dom ← (← (← l.getObjVal? "dom").getArr?).toList.mapM fun m => m.getNat?
      lemmas := lemmas.push (dom, ← get (← nat l "root"))
  let root ← match j.getObjVal? "root" with
    | .ok r => get (← r.getNat?)
    | .error _ => match built.back? with
      | some t => pure t
      | none => throw "no nodes"
  return (← nat j "budget", lemmas.toList, root, nodes.size)

structure TreeCert where
  box : Box
  n : Nat
  masks : List Nat
  cost : Nat
  cells : List (Pos × Nat)
  budget : Nat
  lemmas : List (List Nat × T3)
  root : T3
  nodes : Nat

def parseTreeCert (j : Json) : Except String TreeCert := do
  let box ← match (← (← j.getObjVal? "box").getArr?).toList with
    | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
    | _ => throw "box has three sizes"
  let masks ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun (m : Json) => m.getNat?
  let cells ← (← (← j.getObjVal? "witness").getArr?).toList.mapM fun (c : Json) => do
    match (← c.getArr?).toList with
    | [x, y, z, k] => return ((⟨← x.getInt?, ← y.getInt?, ← z.getInt?⟩ : Pos), ← k.getNat?)
    | _ => throw "a witness cell is [x, y, z, kind]"
  let (budget, lemmas, root, nodes) ← parseTree (← j.getObjVal? "tree")
  return ⟨box, ← nat j "inputs", masks, ← nat j "cost", cells, budget, lemmas, root, nodes⟩

def natList (s : String) : Except String (List Nat) :=
  (s.splitOn ",").filter (· ≠ "") |>.mapM fun t => match t.toNat? with
    | some v => pure v
    | none => throw s!"not a number: {t}"

/-- The Φ mode of an entry from its `key` (`phi={}`: default; `lazy_dust_merge`: merged). -/
def phiModeOfKey (j : Json) : Option Bool :=
  match j.getObjValAs? String "key" with
  | .ok k =>
    if (k.splitOn "\"lazy_dust_merge\": Bool(true)").length > 1 then some true
    else if (k.splitOn "|phi={}|").length > 1 then some false
    else none
  | .error _ => none

structure Query where
  masks : List Nat
  sigma : List Nat
  tau : List Nat

/-- Judge one certificate file; the report line and whether it passed. -/
def judge (f : System.FilePath) (query : Option Query) (phiOverride : Option (Option Bool)) :
    IO (Bool × String) := do
  let t0 ← IO.monoMsNow
  let text ← IO.FS.readFile f
  let j ← match Json.parse text with
    | .ok j => pure j
    | .error e => return (false, s!"REJECTED {f}: JSON: {e}")
  match j.getObjValAs? String "kind" with
  | .ok "search-tree" =>
    match parseTreeCert j with
    | .error e => return (false, s!"REJECTED {f}: parse error: {e}")
    | .ok c =>
      let t1 ← IO.monoMsNow
      -- `ttQueryOk3` already contains `treeEntryOk3`: evaluate the entry once.
      let ok := decide (c.budget + 1 = c.cost) && match query with
        | none => treeEntryOk3 (ttInst c.box c.n c.masks) c.budget c.lemmas c.root c.cells
        | some q => ttQueryOk3 c.box c.n c.budget c.masks c.lemmas c.root c.cells q.sigma q.tau q.masks
      let t2 ← IO.monoMsNow
      let qs := match query with
        | none => ""
        | some q => s!", query {q.masks} via σ {q.sigma}"
      -- Track L2b: the Φ optimum (`phiOptL_of_treeEntry`, `phiQueryOk3_sound`).
      let phi := match phiOverride with
        | some p => p
        | none => phiModeOfKey j
      let qmasks := match query with
        | none => c.masks
        | some q => q.masks
      let phiLine ← match phi with
        | none => pure "; Φ: no mode (physical optimum only)"
        | some merged =>
          let name := if merged then "merged" else "default"
          if !ok then pure ""
          else if c.budget > 15 then pure s!"; Φ ({name}): budget above 15 (physical optimum only)"
          else
            let p0 ← IO.monoMsNow
            let w := phiWitOk (phiModeOf merged).1 (phiModeOf merged).2 c.box c.n qmasks c.cost c.cells
            let p1 ← IO.monoMsNow
            pure (if w then s!"; Φ-optimal (mode {name}), phi check {p1 - p0} ms"
              else s!"; Φ ({name}): witness is not a Φ solution (physical optimum only), phi check {p1 - p0} ms")
      return (ok, s!"{if ok then "VERIFIED" else "REJECTED"} {f}: search-tree, optimum {c.cost} (budget {c.budget} refuted, {c.nodes} nodes, {c.lemmas.length} lemmas, witness {c.cells.length} cells){qs}, parse {t1 - t0} ms, check {t2 - t1} ms{phiLine}")
  | .ok "lrat" =>
    let dir := f.parent.getD "."
    let r : Except String (String × String) := do
      return (← (← j.getObjVal? "cnf").getStr?, ← (← j.getObjVal? "lrat").getStr?)
    match r with
    | .error e => return (false, s!"REJECTED {f}: {e}")
    | .ok (cnfName, lratName) =>
      let cnfBytes ← IO.FS.readBinFile (dir / cnfName)
      match LratCheck.parseDimacs cnfBytes with
      | .error e => return (false, s!"REJECTED {f}: DIMACS: {e}")
      | .ok cnf =>
        let proof ← LRAT.loadLRATProof (dir / lratName)
        let t1 ← IO.monoMsNow
        let ok := LRAT.check proof cnf
        let t2 ← IO.monoMsNow
        return (ok, s!"{if ok then "VERIFIED" else "REJECTED"} {f}: lrat, {cnf.clauses.size} clauses, {proof.size} steps, parse {t1 - t0} ms, check {t2 - t1} ms")
  | .ok k => return (false, s!"REJECTED {f}: unknown kind {k}")
  | .error _ => return (false, s!"REJECTED {f}: no kind")

def main (args : List String) : IO UInt32 := do
  -- `opt-check [--query M --sigma S --tau T] [--phi default|merged|off] FILE.json|DIR ...`
  let mut files : Array System.FilePath := #[]
  let mut qm : Option String := none
  let mut qs : Option String := none
  let mut qt : Option String := none
  let mut phiOverride : Option (Option Bool) := none
  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--query" :: v :: r => qm := some v; rest := r
    | "--sigma" :: v :: r => qs := some v; rest := r
    | "--tau" :: v :: r => qt := some v; rest := r
    | "--phi" :: v :: r =>
      rest := r
      phiOverride := match v with
        | "default" => some (some false)
        | "merged" => some (some true)
        | _ => some none
    | t :: r =>
      rest := r
      let path : System.FilePath := t
      if ← path.isDir then
        for e in ← path.readDir do
          if e.path.toString.endsWith ".opt.json" then files := files.push e.path
      else files := files.push path
    | [] => pure ()
  let query ← match qm, qs, qt with
    | none, none, none => pure none
    | some m, some s, some t =>
      match natList m, natList s, natList t with
      | .ok m, .ok s, .ok t => pure (some ⟨m, s, t⟩)
      | _, _, _ => IO.eprintln "bad --query/--sigma/--tau"; return 2
    | _, _, _ => IO.eprintln "--query, --sigma and --tau go together"; return 2
  files := files.qsort (·.toString < ·.toString)
  if files.isEmpty then
    IO.eprintln "usage: opt-check [--query M --sigma S --tau T] [--phi default|merged|off] FILE.opt.json|DIR ..."
    return 2
  let mut bad := 0
  for f in files do
    let (ok, line) ← judge f query phiOverride
    if !ok then bad := bad + 1
    IO.println line
  return if bad == 0 then 0 else 1

end RedstoneFormal.OptCheck

def main (args : List String) : IO UInt32 := RedstoneFormal.OptCheck.main args
