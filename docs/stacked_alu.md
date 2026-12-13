# Stacked 8-bit ALU

[Open the structure in the NBT viewer](https://redstone-compiler.github.io/redstone-compiler/?example=stacked-alu8.nbt).
Leave Trace off. Set all eight A switches and `b_0` with the opcode at zero.
The byte wraps to zero and C and Z light. Switch on `op_0` to subtract
one from 255. Y becomes 254, C stays on and N lights.

## Interface

A, B and Y are bytes. Suffix 0 denotes the least significant bit on
each bus, including the three opcode switches. For every operation N
mirrors `y_7` and Z is high exactly when Y is zero.

| Opcode | Y (low byte) | C | V |
| --- | --- | --- | --- |
| 0 | A + B | Carry | Signed overflow |
| 1 | A − B | A ≥ B (no borrow) | Signed overflow |
| 2 | A AND B | 0 | 0 |
| 3 | A OR B | 0 | 0 |
| 4 | A XOR B | 0 | 0 |
| 5 | A | 0 | 0 |
| 6 | A shifted left by one | A bit 7 | 0 |
| 7 | A shifted right by one, zero filled | A bit 0 | 0 |

## Size and timing

| Byte ALU | Compiler X × Y × Z | Footprint | Volume | Non-air blocks | Repeaters | Torches | Peak batches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Flat](compact_alu.md) | 346 × 119 × 4 | 41,174 | 164,696 | 24,539 | 1,607 | 483 | 806 |
| Stacked | 67 × 32 × 73 | 2,144 | 156,512 | 8,856 | 1,065 | 955 | 917 |

Z is vertical. Stacking saves 63.9% of the blocks and 94.8% of the
footprint. The extra height limits the volume saving to 5.0%. Both
counts include supports and switches. The layout uses internal observation
points and permits lever positions to move. It excludes register wiring
and external loads. The register file is a separate example.

The last column measures the maximum simulator event batches for a single
drive in the same 6,251-step walk. Some carry paths in the stack take
longer. The stack uses three-tick repeaters. At one and two ticks,
transitions 32767 → 98304 and 458511 → 65776, respectively, caused
torch burnout in the zero detector even when the final flags looked right.
The input encoding is `A | (B << 8) | (opcode << 16)`.

## Placement

[The builder](../examples/support/alu_stack.rs) places eight copies of a
bit slice at a pitch of eight in Z. Each slice routes A, B, carry or borrow
and their complements along X. A torch taps each required literal. A lit
torch marks a mismatch. Dust along Y combines mismatches and a final
torch lights only when all required literals match. A decoder below the
slices sends shared inhibit signals up torch towers. Each tower can mask
two neighboring product columns.

Addition and subtraction use the same parity columns. Addition propagates
the majority of A, B and carry-in. Subtraction propagates the majority
of inverted A, B and borrow-in. The low opcode bit selects the ripple
equation even during logic operations, when the output masks hide it.
Separate staircases send shifted bits to neighboring slices and route
the two edge bits to C. A vertical reduction collects nonzero bits. Only
the top slice needs arithmetic carry and signed overflow outputs.

## Reproduce

Use a fresh directory for generation. Replay reads the published files
without writing to that directory.

```sh
cargo stacked-alu target/stacked
cargo stacked-alu --replay test/compact
cargo test --release --locked --no-default-features --example stacked_alu
```

[The logic check](../examples/stacked_alu.rs) evaluates the placement
tables for all 524,288 combinations against independent byte arithmetic.
[Shared replay](../examples/support/alu_replay.rs) compares the decoded
NBT and pin map to a fresh build. It then drives the saved world through
6,251 steps covering 1,229 distinct inputs. It allows 61 idle cycles
between drives and checks all 12 outputs, eight carry or borrow taps and
torch burnout after each drive.

These are measurements of a direct construction. Neither all physical
transitions nor in-game behavior have been verified. There is no solver
run, lower bound or optimality claim for this example.
