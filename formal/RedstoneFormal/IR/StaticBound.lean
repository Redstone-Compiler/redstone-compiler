import RedstoneFormal.IR.Basic

/-!
# IR: count summaries, the static bound (level `below`)

The object: the number `blockBoundSupp I.n (outMasks I) fuel` (`Domain/SupportBound.lean`), a
count summary of the instance alone. The projection of a world is that number.

* Bridge (proved): `staticBound_projects`, a wrapper of `Spec.spec_static_bound`. Hypothesis
  `1 ≤ I.n`. (`BlockBound.blockBound ≤ blockBoundSupp` adds nothing new.)
-/

namespace RedstoneFormal.IR

open RedstoneFormal RedstoneFormal.Search RedstoneFormal.Domain RedstoneFormal.Spec

/-- **World → static bound**: every `Spec` member has at least `blockBoundSupp` blocks. -/
def StaticBoundProjects : Prop :=
  ∀ (P : PinRule) (I : Instance) (fuel : Nat), 1 ≤ I.n →
    Projects P I (fun _ : Unit => True) (fun _ => blockBoundSupp I.n (outMasks I) fuel)

/-- **Bridge World → static bound** (`spec_static_bound`). -/
theorem staticBound_projects : StaticBoundProjects :=
  fun _ _ fuel hn _ hw => ⟨(), trivial, spec_static_bound hw hn fuel⟩

end RedstoneFormal.IR
