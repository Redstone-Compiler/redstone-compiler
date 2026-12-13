# Whole-circuit RTL construction and replay

`spec_large` builds a deterministic NOR matrix from RTL. It reads no stored
layouts, cell candidates, seed circuits or search results. The template
chooses the box and pins. It runs without either search engine. There is no
checked lower bound, Lean witness or claim of optimality here.

## Try the examples

Open the [8-bit adder](https://redstone-compiler.github.io/redstone-compiler/?example=matrix-adder8.nbt),
[seven-segment decoder](https://redstone-compiler.github.io/redstone-compiler/?example=matrix-decoder.nbt)
or [8-bit ALU](https://redstone-compiler.github.io/redstone-compiler/?example=matrix-alu8.nbt).
Keep tracing off when switching inputs. Interactive event budgets scale with
block count, while trace mode retains its smaller limits because it stores
world snapshots. The NBT starts with every input low and torches settled.
The sidecar lists both input and output positions. The CLI regression test
replays the files under `test/spec_large` against a fresh build.

## Reproduce

From the repository root with dependencies already cached, use a fresh
directory for each build. The final command rechecks the saved ALU in place.

```sh
cargo build --release --offline --no-default-features --example spec_large
target/release/examples/spec_large adder8 target/matrix-adder8
target/release/examples/spec_large decoder target/matrix-decoder
target/release/examples/spec_large alu8 target/matrix-alu8
target/release/examples/spec_large alu8 target/matrix-alu8 --replay
```

`python3 tools/spec_large/check.py` builds the release example, runs each
workload twice in a temporary directory and tests rejection of changed pins,
a substituted NBT, an out-of-range drive and reuse of an existing directory.

## What is checked

| Design | Logical assignments | NOR gates | Box X × Y × Z | Non-air blocks | NBT drives | Distinct physical inputs |
|---|---:|---:|---|---:|---:|---:|
| adder8 | 65,536 | 92 | 200 × 157 × 4 | 9,048 | 69 | 68 |
| decoder | 16 | 24 | 96 × 61 × 4 | 3,216 | 512 | 16 |
| alu8 | 524,288 | 360 | 1004 × 381 × 4 | 120,277 | 149 | 131 |

Logical checking evaluates the complete NOR program in batches of 64 input
assignments and compares every output with independent arithmetic or named
segments. The interface must exactly match the expected input and output bits.

Physical checking reloads the written NBT and JSON endpoints. It checks them
against the freshly generated circuit, starts a settled simulator and drives
one continuous sequence. After each drive, it checks all primary and internal
inverted rails, all named outputs, and every torch for burnout. The simulator
allows 10,000 cycles and 5,000,000 events per settle or drive, with 61 idle
cycles before each drive. Burnout counting starts after initial settling.
Dimensions use the compiler's XYZ coordinates before NBT import padding.

The decoder drives every ordered pair of digit values, including unchanged
pairs. The default adder and ALU walks change one switch per step. They visit carry,
borrow, signed overflow, alternating bits and shifts, including all eight
ALU operations. These walks sample physical behavior. They leave most input
states and transitions unchecked. They give no in-game timing guarantee.

## Simultaneous ALU input changes

The original layout burned out a torch on the transition from all inputs high
to `0x55aa`. Sharing the carry chain and setting repeaters to four ticks fixed
that transition. A separate stress test exposed another failure at
`207118 → 48742`. The current layout also staggers arrivals at the matrix.
A 48-block input section restores power every twelve blocks. Input rail
`i` uses another `2 × i` repeaters there, with indices starting at zero.
All levers still change together in a single simulator drive. This increases
propagation delay and does not establish safety for arbitrary transitions.

The CLI test runs the two previously failing sequences in addition to the
default walk in the table. Both pass on the generated NBT, with the same
burnout checks, idle time and event limits. Replay leaves the original
report untouched.

```sh
printf '[0,524287,21930]\n' >target/matrix-stress.json
target/release/examples/spec_large alu8 target/matrix-alu8 --replay target/matrix-stress.json
printf '[207118,48742]\n' >target/matrix-stress.json
target/release/examples/spec_large alu8 target/matrix-alu8 --replay target/matrix-stress.json
```

Two additional seeded stress walks of 128 and 256 drives passed on this
layout. To reproduce those measurements independently of the quick check,
run the following commands after building the ALU.

```sh
python3 - <<'PYTHON'
import json, random
for seed, count in [(4201, 128), (8221, 256)]:
    rng = random.Random(seed)
    with open(f"target/matrix-{seed}.json", "w") as file:
        json.dump([rng.randrange(1 << 19) for _ in range(count)], file)
PYTHON
for seed in 4201 8221; do
  target/release/examples/spec_large alu8 target/matrix-alu8 --replay "target/matrix-$seed.json"
done
```

Custom walks are nonempty JSON arrays of unsigned input assignments. Each
entry drives all differing switches together. Inputs pack least-significant
bit first in `interface.json` order. Use `a | (b << 8) | (op << 16)` for
the ALU, omit the opcode for the adder, or use 0 through 15 for the digit.

## Construction and provenance

- The example generates eight instances of a one-bit full adder in Verilog,
  with a low initial carry and a nine-bit sum. Each slice instantiates two
  [half adders](../examples/support/rtl/half_adder.v) and an
  [OR gate](../examples/support/rtl/or2.v) from the same RTL modules as
  the small-circuit search CLI. Only the RTL definitions are shared.
- The decoder instantiates the minimized RTL in
  [bcd_to_7seg_minimized.v](../test/alu_display/bcd_to_7seg_minimized.v)
  through [bcd_digit_to_7seg.v](../test/alu_display/bcd_digit_to_7seg.v).
  Blank is tied low. Digits 10 through 15 turn every segment off.
- The physical [ALU wrapper](../examples/support/rtl/alu8_shared.v)
  instantiates [add_sub8.v](../test/alu_display/add_sub8.v) for one shared
  carry chain. Every build and replay checks both this implementation and
  the original [alu8.v](../test/alu_display/alu8.v) over all 524,288 inputs
  against the same independent arithmetic and flags oracle.
  The negative flag and result bit seven share one physical observation.
  Carry on subtraction denotes no borrow.

`LogicalDesign` flattens hierarchy to a shared Boolean graph. The shared
`NorNetlist` folds positive ORs and orders gates by output cone. The matrix
emits any remaining OR as NOR followed by inversion. The geometry generalizes
the crossing from [whole_decoder_matrix.rs](../examples/whole_decoder_matrix.rs).
A switch on the minimum-X face feeds an inverted rail. At each input tap a
repeater and torch inject the positive value into an upper dust column. Their
OR is the complement of the next NOR signal. A staircase returns that signal
to a horizontal rail. The allocator reuses rows beyond their last consumer
and shares columns between disjoint spans. A terminal torch restores the
positive output polarity. Pins can be internal observations.

Each build saves `source.v`, `logical.rcir`, `matrix.json` (row dependencies
and probes), `circuit.rcell`, `circuit.nbt`, `interface.json` and
`circuit.outputs.json`. It writes `report.json` only after successful replay.
The report lists the precise drive order, coverage and timings. Read-only
replay regenerates the built-in design, checks the source, saved NBT and pin
files, and prints a new report. It ignores the saved intermediate files and
prior report.
