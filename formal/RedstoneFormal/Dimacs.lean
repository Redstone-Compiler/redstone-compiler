import Std.Sat.CNF
import Std.Tactic.BVDecide.LRAT.Parser

/-!
# DIMACS parsing for the LRAT checkers

Shared by `lake exe lrat-check` (`LratCheck.lean`) and `lake exe opt-check`
(`OptCheck.lean`). Part of the trusted base: variable `v` becomes atom `v - 1`,
the convention of the checker's own LRAT clause conversion.
-/

open Std.Sat Std.Tactic.BVDecide

namespace RedstoneFormal.LratCheck

/-- Integers of a DIMACS body, skipping `c` and `p` lines. -/
def dimacsInts (bytes : ByteArray) : Except String (Array Int) := Id.run do
  let mut out : Array Int := #[]
  let mut i := 0
  let n := bytes.size
  let mut lineStart := true
  let mut skip := false
  while i < n do
    let b := bytes.get! i
    if b == 10 then
      lineStart := true
      skip := false
      i := i + 1
    else if skip || b == 32 || b == 9 || b == 13 then
      i := i + 1
    else if lineStart && (b == 99 || b == 112) then
      -- `c` comment or `p cnf` header
      skip := true
      i := i + 1
    else
      lineStart := false
      let neg := b == 45
      if neg then i := i + 1
      let mut v : Nat := 0
      let mut digits := 0
      while i < n && bytes.get! i ≥ 48 && bytes.get! i ≤ 57 do
        v := v * 10 + (bytes.get! i - 48).toNat
        digits := digits + 1
        i := i + 1
      if digits == 0 then
        return .error s!"bad byte {b} at {i}"
      out := out.push (if neg then -(v : Int) else v)
  return .ok out

/-- Clauses of a DIMACS file; literal `v` is atom `v.natAbs - 1`, sign = polarity. -/
def parseDimacs (bytes : ByteArray) : Except String (CNF Nat) := do
  let ints ← dimacsInts bytes
  let mut clauses : Array (CNF.Clause Nat) := #[]
  let mut cur : List (Literal Nat) := []
  for v in ints do
    if v == 0 then
      clauses := clauses.push (CNF.Clause.ofLiterals cur.reverse)
      cur := []
    else
      cur := (v.natAbs - 1, decide (v > 0)) :: cur
  if !cur.isEmpty then
    throw "the last clause has no terminating 0"
  return ⟨clauses⟩

end RedstoneFormal.LratCheck
