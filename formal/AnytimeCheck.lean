import RedstoneFormal.SpecWitnessCache
import Lean.Data.Json
import RedstoneFormal.FullAdderBound
import RedstoneFormal.SearchTreeFormat

/-!
# `lake exe anytime-check`: anytime lower bounds and witness upper bounds

An empty `"outputs"` list is rejected: it would make every layout with `n` levers realize the
instance. The `ACCEPTED` line names the instance (box, `n`, output masks) the bounds are about.

Reads `anytime-search-tree/1` certificates (JSON; format in `docs/anytime_bounds.md` §4) and
runs `Spec.FullAdderBound.replay` on the instance `⟨box, inputs, outputs.map maskFn⟩`
(`= ttInst box inputs outputs`, `Spec.maskInst_eq`). An accepted tree prints `L=…` (`inf`
for `∞`). By `Spec.FullAdderBound.replay_sound` every `Spec` member under any pin rule has at least `L`
blocks. Each Spec-only floor applies only after the Realizes tree passes. With a
`"witness"` that `Spec.specWitOk` accepts it also prints `U=…`, and
`Spec.FullAdderBound.interval` puts the `Spec` optimum in `[L, U]`.

The JSON → tree translation is part of the trusted base, as in `search-check`.

`anytime-check [-t THREADS] [-p PAR] FILE.json ...`: lemmas in `THREADS` tasks (default 8),
root splits parallel down to depth `PAR` (default 6).
-/

open Lean
open RedstoneFormal.Physics
open RedstoneFormal.Search
open RedstoneFormal.Search.Core
open RedstoneFormal.Search.Anytime
open RedstoneFormal.SearchTreeFormat

namespace RedstoneFormal.AnytimeCheck

/-- A lemma value: a number, or `null` for `∞`. -/
def parseLB (j : Json) : Except String LB :=
  match j with
  | .null => pure .top
  | _ => do return .val (← j.getNat?)

def parseHints (j : Json) : Except String (List Hint) :=
  match j.getObjVal? "states" with
  | .ok arr => do
    (← arr.getArr?).toList.mapM fun (h : Json) => do
      match (← h.getArr?).toList with
      | [m, ls] => return ((← m.getNat?), ← (← ls.getArr?).toList.mapM fun (l : Json) => l.getNat?)
      | _ => throw "a state hint is [litMask, levels]"
  | .error _ => pure []

/-- One node; children are earlier nodes. -/
def parseNode (built : Array AT) (j : Json) : Except String AT := do
  let child (k : String) : Except String AT := do
    let i ← nat j k
    if h : i < built.size then return built[i] else throw s!"node refers forward to {i}"
  if let .ok leaf := j.getObjValAs? String "leaf" then
    match leaf with
    | "open" =>
      match j.getObjVal? "value" with
      | .ok v => return .bound (← v.getNat?)
      | .error _ => return .lb
    | "dead" => return .dead
    | "levers" => return .levers
    | "noOut" => return .noOut
    | "noTorch" => return .noTorch (← nat j "out") (← nat j "x") (← nat j "y")
    | "empty" => return .empty (← parsePos (← j.getObjVal? "cell"))
    | "sem" => return .sem (← parseHints j)
    | l => throw s!"unknown or budget-relative leaf {l}"
  else if (j.getObjVal? "fix").isOk then
    return .fix (← child "fix")
  else if (j.getObjVal? "cap").isOk then
    return .cap (← nat j "cap") (← parseHints j) (← child "child")
  else if (j.getObjVal? "ref").isOk then
    return .ref (← nat j "ref")
  else if (j.getObjVal? "mref").isOk then
    return .mref (← nat j "mref")
  else if let .ok cell := j.getObjVal? "split" then
    return .split (← parsePos cell) (← nat j "mask") (← child "yes") (← child "no")
  else throw "a node is a leaf, fix, cap, ref, mref or split"

/-- The witness block. -/
structure Wit where
  cells : List (Pos × Nat)
  sigma : List Nat
  blocks : Nat
  pins : String

structure File where
  box : Box
  n : Nat
  masks : List Nat
  cert : Cert
  nodes : Nat
  wit : Option Wit

def parseFile (j : Json) : Except String File := do
  match j.getObjValAs? String "format" with
  | .ok "anytime-search-tree/1" => pure ()
  | .ok f => throw s!"format {f}"
  | .error _ => throw "no format"
  let box ← match (← (← j.getObjVal? "box").getArr?).toList with
    | [x, y, z] => pure (Box.mk (← x.getNat?) (← y.getNat?) (← z.getNat?))
    | _ => throw "box"
  let n ← nat j "inputs"
  let masks ← (← (← j.getObjVal? "outputs").getArr?).toList.mapM fun (m : Json) => m.getNat?
  if masks.isEmpty then throw "no outputs (an empty output list makes every layout trivially realize the instance)"
  let fuel ← match j.getObjVal? "fuel" with
    | .ok f => f.getNat?
    | .error _ => pure 6
  let nodes ← (← j.getObjVal? "nodes").getArr?
  let mut built : Array AT := Array.mkEmpty nodes.size
  for node in nodes do
    built := built.push (← parseNode built node)
  let get (i : Nat) : Except String AT :=
    if h : i < built.size then pure built[i] else throw s!"no node {i}"
  let mut lemmas : Array (List Nat × LB × AT) := #[]
  for l in ← (← j.getObjVal? "lemmas").getArr? do
    let dom ← (← (← l.getObjVal? "dom").getArr?).toList.mapM fun m => m.getNat?
    let v ← parseLB (← l.getObjVal? "value")
    lemmas := lemmas.push (dom, v, ← get (← nat l "root"))
  let root ← get (← nat j "root")
  let wit ← match j.getObjVal? "witness" with
    | .error _ => pure none
    | .ok .null => pure none
    | .ok w => do
      let cells ← (← (← w.getObjVal? "cells").getArr?).toList.mapM fun (c : Json) => do
        match (← c.getArr?).toList with
        | [x, y, z, k] => return ((⟨← x.getInt?, ← y.getInt?, ← z.getInt?⟩ : Pos), ← k.getNat?)
        | _ => throw "a witness cell is [x, y, z, kind]"
      let sigma ← (← (← w.getObjVal? "sigma").getArr?).toList.mapM fun (s : Json) => s.getNat?
      let pins := match w.getObjValAs? String "pins" with
        | .ok p => p
        | .error _ => "phi"
      pure (some ⟨cells, sigma, ← nat w "blocks", pins⟩)
  return ⟨box, n, masks, ⟨fuel, lemmas, root⟩, nodes.size, wit⟩

def pinRule : String → Option Spec.PinRule
  | "phi" => some Spec.phiPins
  | "face" => some Spec.facePins
  | "any" => some Spec.anyPins
  | _ => none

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
    match Json.parse (← IO.FS.readFile f) >>= parseFile with
    | .error e =>
      bad := bad + 1
      IO.println s!"REJECTED {f}: parse error: {e}"
    | .ok F =>
      let I : Instance := ⟨F.box, F.n, F.masks.map (maskFn F.n)⟩
      let t1 ← IO.monoMsNow
      let r := Spec.FullAdderBound.replay F.box F.n F.masks F.cert (threads - 1) par
      let t2 ← IO.monoMsNow
      match r with
      | none =>
        bad := bad + 1
        IO.println s!"REJECTED {f}: a split is outside the box, a leaf or cap claim fails or a lemma value is too high ({F.nodes} nodes, {F.cert.lemmas.size} lemmas, check {t2 - t1} ms)"
      | some v =>
        IO.println s!"L={v.toString}"
        let mut wl := ""
        if let some W := F.wit then
          match pinRule W.pins with
          | none =>
            bad := bad + 1
            IO.println "U=rejected"
            wl := s!", witness: unknown pin rule {W.pins}"
          | some P =>
            let t3 ← IO.monoMsNow
            let ok := Spec.specWitOk P I W.blocks W.cells W.sigma
            let t4 ← IO.monoMsNow
            if ok then
              IO.println s!"U={W.blocks}"
              wl := s!", witness {W.cells.length} cells, pins {W.pins}, check {t4 - t3} ms"
            else
              bad := bad + 1
              IO.println "U=rejected"
              wl := s!", witness REJECTED (pins {W.pins})"
        IO.println s!"anytime-check {f}: ACCEPTED, instance box {F.box.sx}x{F.box.sy}x{F.box.sz}, n={F.n}, outputs={F.masks}, fuel {F.cert.fuel}, {F.nodes} nodes, {F.cert.lemmas.size} lemmas, parse {t1 - t0} ms, check {t2 - t1} ms ({threads} threads, par {par}){wl}"
  return if bad == 0 then 0 else 1

end RedstoneFormal.AnytimeCheck

def main (args : List String) : IO UInt32 := RedstoneFormal.AnytimeCheck.main args
