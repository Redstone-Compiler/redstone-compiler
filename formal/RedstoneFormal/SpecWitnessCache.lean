import RedstoneFormal.SpecWitness

/-!
Cache the static feed relation across stage rounds and the settled simulation
across probes. The executable uses the following equality for the whole
Boolean verdict. Neither the proof APIs nor the certificate format change.
-/
namespace RedstoneFormal.Spec
open RedstoneFormal.Physics RedstoneFormal.Domain RedstoneFormal.Geo
open RedstoneFormal.Search RedstoneFormal.Search.Core RedstoneFormal.Search.Lib

private def cachedStages (w : World) (cells : List Pos) : Pos → Nat :=
  let edges := cells.map fun t => (t, cells.map fun s =>
    (s, allSources.map fun f => allSinks.map fun j => (feeds w s t f j, j)))
  let round := fun (l : List (Pos × Nat)) => edges.map fun (t, sources) =>
    let a := sources.foldl (fun m (s, fs) => fs.foldl (fun m js => js.foldl (fun m e =>
      if e.1 then max m (lookupNat l s + (if e.2 == .repeater then 1 else 0)) else m) m) m)
      (lookupNat l t)
    match w t with
    | .torch ta => (t, max a (lookupNat l (t.step ta.dir) + 1))
    | _ => (t, a)
  lookupNat (Nat.repeat round (cells.length + 1) [])

private theorem stages_eq : stageOf = cachedStages := by
  funext w cells
  simp only [stageOf, cachedStages, List.map_map, List.foldl_map, Function.comp_def]
  rfl

def cachedWitOk (P : PinRule) (I : Instance) (b : Nat) (cells : List (Pos × Nat)) (σ : List Nat) : Bool :=
  let w := witWorld I.box cells
  let nz := nonAir I.box w
  let L := switches I.box w
  supportCheck w nz && gateAcyclicCheck w nz (cachedStages w nz) &&
    blocks w I.box.cells == b && L.length == I.n &&
    L.all (fun p => P.lever I.box p) &&
    L.all (fun p => decide (lk L σ 0 p < I.n)) &&
    L.all (fun p => L.all fun q => p == q || lk L σ 0 p != lk L σ 0 q) &&
    (let rows := (List.range (2 ^ I.n)).map fun x =>
       let inp := encOf L σ x
       let s := simulate I.box w inp
       (x, settledOn w s inp I.box.cells, s)
     I.outs.all fun f => nz.any fun o => P.out I.box o && (outB (w o) &&
       rows.all fun r => r.2.1 && obsAt w o r.2.2 == f r.1))

@[csimp] theorem specWitOk_eq_cached : specWitOk = cachedWitOk := by
  funext P I b cells σ
  simp only [specWitOk, cachedWitOk, stages_eq, goodOut, List.all_map]
  <;> rfl

end RedstoneFormal.Spec
