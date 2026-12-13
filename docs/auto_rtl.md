# Automatic Verilog to NBT mapping

The [carry mapper](spec_carry.md) recognizes full-width unsigned ripple sums
on the existing a, b and sum interface. It combines a cold Spec search with
physical library tiles and local repairs. Run it on the [byte adder](../test/auto/adder8.v)
with `cargo auto-rtl test/auto/adder8.v target/byte`. Its files, pinned Lean
checker and verification protocol are documented separately.

For other combinational Verilog the general mapper reads the source, builds a
logic graph, explores equivalent NOR networks, places and routes them, assigns
repeater delays and simulates a saved structure. It has no circuit registry,
gate library selected by module name, opcode input convention, seed NBT or
per-design configuration. The wall torches, crossing geometry and routing
algorithm are implemented by hand. The selected logic, track assignments,
pin positions and repeater settings are generated from the input.

## Run the NOR mapper

Use a fresh output directory. The commands below use the ordinary ALU
[RTL](../test/alu_display/alu8.v) with two additions and a conditional right
operand. The previous manually shared arithmetic module is unnecessary.

```sh
cargo auto-rtl test/alu_display/alu8.v target/auto-byte
cargo auto-rtl test/alu_display/alu8.v target/auto-byte --replay
(cd formal && lake build nor-check)
formal/.lake/build/bin/nor-check target/auto-byte/reference.json target/auto-byte/mapped.json
```

The first command writes the source, the two NOR plans, editable
`circuit.rcell`, `circuit.nbt`, `circuit.outputs.json` and `report.json`.
Replay regenerates candidates from source and compares both plans, physical
document, pins and decoded NBT. It ignores the old report. To check another
sequence, append a JSON filename after `--replay`. This file holds a nonempty
array of unsigned assignments. Bit 0 refers to the first entry in
`reference.json`'s ordered input list. The sequence runs on the saved world
after selection, so it cannot tune the chosen placement.

For a flat bank of active-high latches, use
[`cargo auto-storage`](auto_storage.md). It infers the storage elements
from their processes and allocates shared tracks by connectivity.

## Published runs

| Viewer | Input | Mapping or NOR gates before → after | Compiler X × Y × Z | Blocks | Default drives |
| --- | --- | ---: | --- | ---: | ---: |
| [Adder](https://redstone-compiler.github.io/redstone-compiler/?example=auto-adder8.nbt) | [Unsigned sum](../test/auto/adder8.v) | [Spec carry](spec_carry.md) | 17 × 16 × 10 | 1,078 | 289 + 65,536 static |
| [Decoder](https://redstone-compiler.github.io/redstone-compiler/?example=auto-decoder.nbt) | [BCD case table](../test/alu_display/bcd_to_7seg.v) with [blank tied low](../test/alu_display/bcd_digit_to_7seg.v) | 76 → 21 | 48 × 29 × 5 | 1,271 | 512 |
| [ALU](https://redstone-compiler.github.io/redstone-compiler/?example=auto-alu8.nbt) | [Original byte ALU](../test/alu_display/alu8.v) | 383 → 206 | 398 × 81 × 5 | 23,327 | 376 |
| [Two registers](https://redstone-compiler.github.io/redstone-compiler/?example=auto-storage.nbt) | [Two enables, one shared byte](../examples/support/rtl/storage.v) | Latches | 26 × 7 × 4 | 310 | 4,096 |

Leave Trace off. For example, try A = 255, B = 1 and opcode 0 in the
ALU. Y should read zero with C and Z high. The switch and output names
come from the generated pin file.

Block counts include all supports and switches. In the NOR mapper pin locations are free,
including internal observations. The [earlier matrix](spec_large.md)
used 9,048, 3,216 and 120,277 blocks respectively for the same three
functions. Its sources used structural adder slices, minimized segment
logic and manually shared arithmetic. These are end-to-end comparisons
with different source implementations. The [hand-designed stack](stacked_alu.md)
still uses fewer blocks at 8,856, with a height of 73. The two-register
example has separate enables and outputs. The [four-word register file](compact_registers.md)
also includes address decode and a read multiplexer.

## How the NOR mapper chooses a circuit

1. [Lowering](../src/ir/logical_lowering/bit_mapping.rs) produces the usual
   bit graph as a reference. A second pass can fuse an unsigned sum followed
   by addition of a zero-extended single bit. It matches the full ordered
   vector of signal IDs and preserves truncation.
2. [Logic mapping](../examples/support/auto_logic.rs) hashes complete truth
   tables, removes redundant inputs, rewrites related cones, tries opposite
   polarities and shares common OR terms. For up to six inputs, a second
   strategy enumerates ternary cubes and greedily covers several output
   functions with shared products. The mapper also tries incremental OR
   reductions when a wide gate keeps many wires live.
3. [Placement](../examples/support/auto_place.rs) orders output cones by
   support, colors overlapping signal lifetimes and exchanges groups of
   tracks. Three fixed search starts use the same budget formula for every
   graph. A lower rail carries an inverted value. Standing torch taps feed
   an upper dust column from both directions. A short staircase returns
   its OR to a free rail. Columns can overlap in X if their spans clear
   one another. The search scores wire lengths and footprint.
4. [Timing](../examples/support/auto_timing.rs) solves difference constraints
   on signal arrivals at each merge. In this simulator model a repeater
   costs its delay plus two event batches. A torch tap costs one. The
   scheduler first seeks equal arrivals, then allows a mismatch of one or
   two batches per tap. It places levers as close to their consumers as
   the delay budget permits. The four combinational signal types involved
   are switches, dust, torches and repeaters with solid supports.
5. Candidates are ranked by permitted skew, then actual block count and
   volume. Each candidate must survive physical replay before publication.
   The ALU uses a 206-gate network even though a 194-gate network was
   available. Gate count alone misses the wires needed to keep signals live.
   Both published NOR runs use zero modeled skew.

## Validation boundary

The CLI checks every logical input assignment against the initial NOR
graph in Rust. The separate Lean executable checks the two serialized
plans. [`check_sound`](../formal/NorCheck.lean) establishes that acceptance
implies equal named Boolean outputs for every assignment. The theorem
starts at parsed plans. It does not verify the Verilog frontend, the JSON
parser, native execution, placement, timing or Minecraft behavior. The Lean
command is part of CI and can be run separately from the Rust CLI.

Replaying the NBT tests every inverted rail, named output and torch for
each settled drive, with 61 idle cycles between drives. Through four inputs
the sequence covers all ordered pairs. Larger designs use boundary patterns,
walking bits and deterministic complementary inputs. These checks sample
physical transitions. There is no optimality bound or SAT run.

The NOR path accepts the existing flat logic frontend's subset
with 1–20 primary input bits, at least one output and at most 127
simultaneously live tracks. Live constant outputs are unsupported. Truth
tables grow exponentially, and the bounded search can fail to find a
replayable layout. A failure provides no evidence of infeasibility.

To run the publication checks after building Lean, run

```sh
(cd formal && lake build nor-check anytime-check carry-check spec-at-check)
cargo build --locked --release --no-default-features --example auto_rtl --example auto_storage --example spec_search --example adder_nbt
python3 tools/auto_rtl/check.py
```

The [check script](../tools/auto_rtl/check.py) reconstructs the decoder
source by joining both modules, regenerates all four fixtures, compares
them to the published files, runs the corresponding Lean checks and
exercises rejection of tampered plans, pin files and NBT.
