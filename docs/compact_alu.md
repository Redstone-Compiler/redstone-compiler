# Compact ALU placement

Open the [one-bit ALU](https://redstone-compiler.github.io/redstone-compiler/?example=compact-alu1.nbt)
or the [eight-bit ALU](https://redstone-compiler.github.io/redstone-compiler/?example=compact-alu8.nbt).
Leave Trace off for the byte. To exercise the carry chain, set all eight A
switches and B bit zero. With opcode zero the result should be zero with
carry and zero flags set. Switch opcode bit zero on for 255 minus 1.

## Measured layouts

| Word | NOR gates | Box X × Y × Z | Footprint | Volume | Non-air blocks | Torches | Repeaters |
|---|---:|---|---:|---:|---:|---:|---:|
| 1 bit | 21 | 46 × 67 × 4 | 3,082 | 12,328 | 1,941 | 68 | 146 |
| 8 bits | 202 | 346 × 119 × 4 | 41,174 | 164,696 | 24,539 | 483 | 1,607 |
| [Earlier RTL matrix](spec_large.md) | 360 | 1004 × 381 × 4 | 382,524 | 1,530,096 | 120,277 | — | — |

Counts include supports and input switches. Z is vertical in compiler
coordinates. The new byte uses 79.6% fewer blocks and 89.2% less volume.
The two byte layouts implement the same truth table with different pin
positions. The earlier matrix takes inputs at one edge. The new placer
allows internal levers and observations, which shortens data wires. The
cost excludes routing to a register file. In particular, the block count
does not establish a result for fixed external pins or an optimality bound.

## Logic and placement

[alu_slice.rs](../examples/support/alu_slice.rs) generates a dedicated NOR
network matching the operations of [alu8.v](../test/alu_display/alu8.v).
There is one shared opcode decoder. For subtraction, invert B and initialize
carry to one. At each bit the generate, kill and propagate signals are AND,
NOR and XOR of A and the adjusted B. Logic operations can reuse them since B
is unchanged for those opcodes. Carry propagates through generate and kill.
Overflow is carry into the sign bit XOR carry out, gated by arithmetic mode.
The result sums the selected terms, including adjacent A bits for shifts.
The one-bit word specializes these equations into products over five inputs.
Its shift result is zero. The byte repeats the internal arithmetic logic
with carry and neighbor connections, then places the graph as a whole.
It does not concatenate eight one-bit files.

| Opcode | Operation | Carry flag |
|---:|---|---|
| 0 | A + B | Carry out |
| 1 | A − B | No borrow |
| 2 | A AND B | 0 |
| 3 | A OR B | 0 |
| 4 | A XOR B | 0 |
| 5 | A | 0 |
| 6 | A shifted left by one | Old high bit |
| 7 | A shifted right by one | Old low bit |

Negative and the top result bit use the same output location. Zero tests
the entire result. The overflow flag clears for opcodes 2 through 7.

[alu_tracks.rs](../examples/support/alu_tracks.rs) reuses a horizontal
track after the last logical use of a signal. It also shares a physical
column among disjoint vertical spans. Inverted signals run horizontally
with three blocks per tap. A bank of side torches feeds an OR column from
either direction. The result steps down onto the next free horizontal
track. Repeaters have delay four. The placer exchanges tracks, or groups
of overlapping lifetimes within two tracks, for 150,000 iterations. It
scores wire spans plus a footprint penalty. Deterministic PRNG seeds 12
and 119 were selected by comparing candidate sizes and replay behavior.
The byte staggers the opcode inputs with 24, 12 and 0 additional repeaters
respectively on bits 0, 1 and 2. A 24,467-block version without this
prefix burnt out an overflow torch when changing from PASS with A=1,
B=254 to ADD with A=255, B=1. The extra 72 blocks increase latency.
All changed levers still switch in the same drive.

Construction reads no layout seed. This heuristic uses neither SAT nor
the direct Spec search. There is no Lean certificate.

## Reproduce

Use a new output directory to generate layouts. Read-only replay checks
the published NBT including its palette and pin map against a fresh build.
The generated JSON holds the gate graph and track assignments. RCELL
holds the physical design and the NBT stores settled all-low inputs.

```sh
cargo compact-alu target/compact-alu
cargo compact-alu --replay test/compact
cargo test --locked --release --no-default-features --example compact_alu
```

[compact_alu.rs](../examples/compact_alu.rs) checks all logical assignments
against arithmetic operations and signed overflow, then reimports each
saved NBT using the viewer's torch initialization. It verifies every rail
and output and rejects burnt-out torches after each drive. The simulator
settles, with 61 idle cycles between input changes.

| Word | Logical cases | NBT drives | Distinct inputs | Peak simulator event batches per drive |
|---|---:|---:|---:|---:|
| 1 bit | 32 | 2,048 | 32 | 160 |
| 8 bits | 524,288 | 6,251 | 1,229 | 806 |

The one-bit walk covers all 1,024 ordered pairs. The byte walk includes
simultaneous input changes that caused burnout in earlier layouts, arithmetic
boundaries, all 64 ordered opcode pairs with complementary operands
and 512 pseudorandom drives. It samples
physical transitions. Event batches measure simulator work and do not give
a Minecraft clock rate. The [memory](compact_memory.md) is a separate cell.
