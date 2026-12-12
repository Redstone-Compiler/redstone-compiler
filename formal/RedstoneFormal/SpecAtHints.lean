import RedstoneFormal.SpecAtCheck

/-!
Untrusted plan for streaming. Expand solid drivers once. For dust, precompute
the maximum possible level contributed by each driving gate up to 14 hops away.
All rows are rechecked against Physics, independently of this compilation.
-/
namespace Hints
open RedstoneFormal RedstoneFormal.Physics RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Core RedstoneFormal.Spec.Pinned

structure Op where
  dst : Nat
  invert : Bool
  -- Each active source contributes the indicated value (one for gates).
  sources : List (Nat × Nat)

structure Plan where
  b : Box
  inputs : List (Nat × Nat)
  ops : Array Op

/-- Incoming signals. Expand block power to direct gate/dust reads.
Strong power alone drives dust through a solid. -/
def drivers (w : World) (p : Pos) (sink : Sink) : List Pos :=
  (Dir6.all.map p.step).flatMap fun q =>
    if w q == .solid then
      if feeds w q p .solid sink then
        (Dir6.all.map q.step).filter fun r => allSources.any fun f =>
          (sink != .dust || f != .dust) && feeds w r q f .solid
      else []
    else if allSources.any fun f => f != .dust && feeds w q p f sink then [q]
    else if sink == .repeater && feeds w q p .dust sink then [q]
    else []

def dustDrivers (b : Box) (w : World) (p : Pos) : List (Nat × Nat) := Id.run do
  let mut visited := [p]
  let mut wave := [p]
  let mut src := []
  for dist in [:15] do
    let mut next := []
    for q in wave do
      for r in drivers w q .dust do src := (cellIdx b r, 15 - dist) :: src
      for n in dustNeighbors w q do
        if !(visited.contains n) then
          visited := n :: visited
          next := n :: next
    if next.isEmpty then break
    wave := next
  return src

def compile (t : Target) (w : World) (nz : List Pos) (σ : Pos → Nat) : Plan := Id.run do
  let b := t.I.box
  let rank := fun p => 2 * σ p + (w p).isDust.toNat
  let mut ops := #[]
  for p in nz.toArray.qsort (fun p q => rank p < rank q) do
    let dst := cellIdx b p
    match w p with
    | .torch a =>
      let q := p.step a.dir
      let ds := (Dir6.all.map q.step).filter fun r => allSources.any fun f => feeds w r q f .solid
      ops := ops.push (Op.mk dst true (ds.map fun r => (cellIdx b r, 1)))
    | .repeater _ =>
      ops := ops.push (Op.mk dst false ((drivers w p .repeater).map fun r => (cellIdx b r, 1)))
    | .dust => ops := ops.push (Op.mk dst false (dustDrivers b w p))
    | _ => pure ()
  return ⟨b, (List.range t.I.n).map (fun i => (cellIdx b (t.lev i), i)), ops⟩

def Plan.eval (plan : Plan) (x : Nat) : Array Nat := Id.run do
  let mut a := Array.replicate plan.b.size 0
  for (i,k) in plan.inputs do a := a.set! i (x.testBit k).toNat
  for op in plan.ops do
    let mut v := 0
    for (i,strength) in op.sources do
      if a[i]! > 0 then v := max v strength
    a := a.set! op.dst (if op.invert then (v == 0).toNat else v)
  return a

end Hints
