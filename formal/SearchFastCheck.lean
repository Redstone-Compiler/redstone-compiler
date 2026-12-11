import RedstoneFormal.SearchCheckFast
import RedstoneFormal.SearchCheckFastS5
import RedstoneFormal.SearchTreeFormat

/-!
# `lake exe search-check-fast`: the fast S3 certificate checker

Reads `s3-search-tree/1` certificates (JSON, as `search-check`) and runs
`Search.Fast.checkFast` (`checkFast_sound`: VERIFIED ⇒ `NoLayoutWithin I b`). The
JSON → tree translation is part of the trusted base, as in `search-check`.

`.s5b` files (`s5-search-tree-bin/1`) go to `Search.FastS5.checkFastS5`
(`checkFastS5_sound`: VERIFIED ⇒ `NoExactLayoutWithin I b`); only their header
(instance, budget) is trusted.

`search-check-fast [-t THREADS] [-p PAR] FILE.json ...`: lemmas in `THREADS` tasks
(default 8), root splits parallel down to depth `PAR` (default 6).
-/

open Lean
open RedstoneFormal.Physics
open RedstoneFormal.Search
open RedstoneFormal.Search.Core
open RedstoneFormal.SearchTreeFormat

namespace RedstoneFormal.SearchFastCheck

def main (args : List String) : IO UInt32 := do
  let rec opts : List String → Nat → Nat → List String → Nat × Nat × List String
    | "-t" :: v :: r, _, p, fs => opts r v.toNat! p fs
    | "-p" :: v :: r, t, _, fs => opts r t v.toNat! fs
    | f :: r, t, p, fs => opts r t p (fs ++ [f])
    | [], t, p, fs => (t, p, fs)
  let (threads, par, files) := opts args 8 6 []
  let mut bad := 0
  for f in files do
    if f.endsWith ".s5b" then
      let t0 ← IO.monoMsNow
      let bs ← IO.FS.readBinFile f
      match parseBinS5 bs with
      | .error e =>
        bad := bad + 1
        IO.println s!"REJECTED {f}: parse error: {e}"
      | .ok (I, b, offs, root) =>
        let t1 ← IO.monoMsNow
        let ok := FastS5.checkFastS5 I b bs offs root (threads - 1) par
        let t2 ← IO.monoMsNow
        if !ok then bad := bad + 1
        IO.println s!"{if ok then "VERIFIED" else "REJECTED"} {f}: s5 (exact layouts), box {I.box.sx}x{I.box.sy}x{I.box.sz}, inputs {I.n}, budget {b}, {bs.size} bytes, {offs.size} lemmas, read {t1 - t0} ms, check {t2 - t1} ms ({threads} threads, par {par})"
      continue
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
