import RedstoneFormal.SpecAtHints

/-!
# Pinned physical carry chains

Bind the compiled S0 checker to the actual pins of a generated unsigned adder.
The checker computes the specification, dependency witnesses and lower bound
from the width and ordered coordinates. It accepts no truth table or lower
bound from the generator. The bound applies only with these pin coordinates.
-/

namespace RedstoneFormal.Spec.Pinned

open Physics Domain Geo Search Search.Core Search.Lib

private theorem sum_periodic (b : Box) (n : Nat) :
    Periodic ⟨b, n+n, adderOuts n⟩ := by
  intro f hf x
  simp only [adderOuts, List.mem_map] at hf
  obtain ⟨j, _, rfl⟩ := hf
  change ((x % 2^n) + (x / 2^n) % 2^n).testBit j =
    ((x % 2^(n+n) % 2^n) + (x % 2^(n+n) / 2^n) % 2^n).testBit j
  rw [Nat.pow_add, Nat.mod_mul_right_mod, Nat.mod_mul_right_div_self, Nat.mod_mod]

private def extreme (pins : List Pos) (key : Pos → Int) : Pos :=
  pins.foldl (fun p q => if key p < key q then q else p) (pins.headD ⟨0,0,0⟩)

/-- Construct the existing checker target with the pin span as its wire bound.
A carry can be sensitized to each operand bit k by setting the other bus to
2^n - 2^k. The dependency checker validates each of these witnesses. -/
def carryTarget (b : Box) (n : Nat) (lev out : Nat → Pos) : Option Target := do
  guard (0 < n && n ≤ 8)
  let I : Instance := ⟨b, n+n, adderOuts n⟩
  let wall := (List.range n).map (fun k => (2^n - 2^k) * 2^n) ++
    (List.range n).map (fun k => 2^n - 2^k)
  let one := (List.range n).map (fun k => (k, 0)) ++ [(0, (2^n-1)*2^n)]
  if hh : hubCheck I.n I.outs n wall one = true then
    let mounts := fun (_ : Nat) => (none : Option Dir6)
    let pins := pinTerms I.n I.outs.length lev out mounts mounts
    let a := extreme pins Pos.x
    let b' := extreme pins (- ·.x)
    let c := extreme pins Pos.y
    let d := extreme pins (- ·.y)
    let e := extreme pins Pos.z
    let f := extreme pins (- ·.z)
    if hp : a ∈ pins ∧ b' ∈ pins ∧ c ∈ pins ∧ d ∈ pins ∧ e ∈ pins ∧ f ∈ pins then
      let lower := (a.x - b'.x).natAbs + (c.y - d.y).natAbs + (e.z - f.z).natAbs + 1
      return ⟨I, lev, out, mounts, mounts, lower, sum_periodic _ _, by
        intro w h
        obtain ⟨ha,hb,hc,hd,he,hf⟩ := hp
        exact h.wire_span_hub (hub_of_check hh) ha hb hc hd he hf⟩
    else none
  else none

end RedstoneFormal.Spec.Pinned
