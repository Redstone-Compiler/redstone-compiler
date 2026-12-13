# Reusing Spec and the carry library for unsigned addition

[Inspect the 8-bit NBT](https://redstone-compiler.github.io/redstone-compiler/?example=auto-adder8.nbt).
Leave Trace off. Set all eight A bits and B bit zero. Only sum bit eight should be high.

```sh
cargo auto-rtl test/auto/adder8.v target/byte
cargo auto-rtl test/auto/adder8.v target/byte --replay
(cd formal && lake build anytime-check carry-check spec-at-check)
formal/.lake/build/bin/anytime-check target/byte/half.json
formal/.lake/build/bin/carry-check target/byte/carry.json
python3 -B tools/carry/at.py target/byte/circuit.nbt
```

The compiler uses the existing [unsigned ripple recognizer](../src/ir/logical_lowering/bit_mapping.rs).
It requires two equal 2-, 4- or 8-bit inputs named `a` and `b`, one full-width
output `sum`, and a match on every interned sum bit including the final carry.
The module name is irrelevant. Unrecognized designs still use the
[NOR mapper](auto_rtl.md). Old NOR exports retain their replay path.

## What gets searched

The [mapper](../examples/support/carry_map.rs) combines three physical cells
inside the [existing chain](carry_tiles.md) envelope. The middle and last cells
are seeds from earlier SAT work. Building this mapping uses no SAT solver.

1. Search the [half adder](../examples/support/rtl/half_adder.v) from an empty
   2 × 3 × 4 box with the existing Spec benchmark profile. Save the tree and
   the 15-block witness before mirroring X. The torch mount provides inverted
   carry. The independent Lean tree replay gives 12 ≤ optimum ≤ 15 for that
   small Spec problem. The assembled chain has different interface constraints.
2. Load the [monotone carry cell](../test/adder-carry-tile-2x16x10.rcell).
   The two ghost planes model the previous carry during local evaluation.
   Normalizing active-low input and output yields sum and majority masks
   150 and 232 with row index a + 2b + 4cin. Adjacent copies share the
   carry interface. The real chain omits the ghost lever and its mount.
3. Use the [63-block full adder](../test/full-adder-exact-optimized-2x8x8.rcell)
   only at the high end, where its positive carry drives no further slice.
   Mirror Y and replace its carry switch. A repeater drives the mount and
   dust feeds the switch's second consumer.
4. Search adapter offsets in order of wire length. Reject overlaps, unsupported
   blocks, cyclic stages and wrong sums after rebuilding and reloading NBT.
   Try deleting each middle-cell site with support propagation, then repairing
   one surviving site within Manhattan distance four. Check the local outputs
   at their original pins. Repeat the candidate across all middle slices and
   test the assembled circuit before keeping an improvement. Stop when no
   proposed edit passes. This is a bounded local search.
5. The [tile checks](../src/transform/place_and_route/local_placer/spec_search/tiles.rs)
   reuse `exact_core::propagate`, the Spec settled-state evaluator and the
   embedder's `stage_relax::stages` path. The [Aeneas proofs](aeneas_evaluation.md)
   cover the propagation and relaxation kernels. Building the dependency
   edges, proposing edits and assembling the tiles remain outside those proofs.

## Results

| Width | Prior chain blocks | New blocks | Internal box X × Y × Z | Prior ticks | New ticks | Static input pairs |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| 2 | 289 | 90 | 5 × 10 × 9 | 26 | 12 | 16 |
| 4 | 621 | 422 | 9 × 16 × 10 | 48 | 36 | 256 |
| 8 | 1,285 | 1,078 | 17 × 16 × 10 | 92 | 80 | 65,536 |

Counts include switches and supports. The viewer orders the axes Y, Z, X.
Ticks are the maximum static path delay. Pin coordinates change between
implementations. The 8-bit design used 1,090 blocks before local repair.
Each of its six middle copies went from 166 to 164 physical blocks.
The former general NOR mapping used 3,540 blocks in a 148 × 43 × 5 box.

## What the checks establish

- [CarryCheck](../formal/CarryCheck.lean) uses the measured local tables in
  `carry.json`. Its composition theorem gives `Spec.adderOuts` at any accepted
  width. Alone, it says nothing about interference at a physical seam.
- [CarryAt](../formal/CarryAt.lean) builds a pinned target using the supplied
  coordinates and a width-derived addition function. The existing compiled
  Lean checker runs on the block kinds decoded from the actual NBT. It
  checks support, pin placement, stages and every static input. At the
  published byte pins, the span argument gives a lower bound of 38 and
  this witness gives an upper bound of 1,078. Mount faces are unrestricted.
  This interval leaves optimality open. The NBT decoder and native execution
  are trusted. The check does not cover temporal behavior or the RTL parser.
- The CLI also checks every static pair in the Rust simulator, starting each
  from a settled clone. A replay file of packed integers uses low bits for
  A and high bits for B. The optional walk follows the standard walk.
  [Publication tests](../tools/carry/check.py) independently re-run the
  saved-file verifier with known regression pairs and 20 walks of 5,000
  drives each. This samples transitions with 61 idle cycles between drives.
- [Independent slice checks](../tools/carry/spec_slices.py) reproduce the
  half-adder certificate and cell, check the OR and majority relations and
  compare the composed masks with the physical slices. Independent cold searches find
  [three full adders](spec_search.md#전가산기) of 36, 38 and 45 blocks,
  each with a checked lower bound of 18. Only the last places all input
  levers on the horizontal boundary. All three require new seam checks.
  The existing chain still uses the cells above.
  Bounds for individual boxes cannot be added together.

Run the full publication suite using the [build instructions](auto_rtl.md).
