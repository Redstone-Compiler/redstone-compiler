# Compact level-sensitive memory

[compact_memory.rs](../examples/compact_memory.rs) constructs a one-bit D latch
and an eight-bit word. Each bit stores the powered state of a data repeater.
A second repeater pointing into its side locks it. A single torch inverts the
write enable (`we`) and feeds all the locks. This deterministic template uses
no stored layout, seed, SAT solver or Spec search. The sizes below are measured
implementations with no optimality proof. The cell uses side locking, so
bounds for other circuit vocabularies need not apply.

Open the [one-bit latch](https://redstone-compiler.github.io/redstone-compiler/?example=compact-memory1.nbt)
or [eight-bit word](https://redstone-compiler.github.io/redstone-compiler/?example=compact-memory8.nbt).
Run `cargo compact-memory --replay test/compact` to verify both published structures.

## Operation

The exported NBT starts at zero with all switches off. Data and output names
are little endian. Bit 0 uses `d_0` and `q_0`.

1. Set the data with `we` off. The stored word holds.
2. Turn `we` on. Every output follows its data input, including further
   changes while `we` stays on.
3. Keep data stable, turn `we` off and let the circuit settle. Changing data
   now leaves the outputs unchanged.

For example, set `d_0`, `d_2`, `d_5` and `d_7`, then turn `we` on and off.
Clear all the data levers. The outputs should still show 0xA5. Turning `we`
on again clears the stored byte. Reloading the original file starts a new
session at zero.

## Geometry

| Width | X × Y × Z | Footprint | Volume | Non-air blocks | Levers | Repeaters | Dust |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 × 3 × 2 | 6 | 12 | 9 | 2 | 2 | 0 |
| 8 | 10 × 5 × 2 | 50 | 100 | 73 | 9 | 16 | 9 |

Dimensions use compiler coordinates, with Z vertical. Block totals include
supports, switches and output pads. The eight-bit footprint averages 6.25
horizontal positions per bit. Its two four-bit rows share a central lock rail.
Within each row, the data repeaters are three columns apart. The end bits
face outwards, saving four output pads. The middle two face separate solid
pads that can feed receivers on the adjacent edge.

Top layer of the byte, with X increasing rightwards and Y downwards

```text
<DD>##<DD>
^..^..^..^
----T-----
v..v..v..v
<DD>##<DD>
```

Arrows point along repeater output. D marks a data lever, # a read pad, T the
torch and - the shared dust rail. The write lever sits one layer below at
(4, 1, 0), attached to the block under the torch. Output metadata marks the
storage repeaters themselves. For a physical load, take bits 0 and 4 from
the negative X edge and bits 3 and 7 from the positive X edge. Take bits
1 and 2 through the pads on the negative Y edge and 5 and 6 through the pads
on the positive Y edge.

## Reproduce

Use a fresh output directory for generation. The last command checks both
saved NBT structures, including palette states, and the two pin maps against
fresh construction before running them. It ignores the saved report and
leaves the directory untouched.

```sh
cargo test --locked --release --no-default-features --example compact_memory
cargo run --locked --release --no-default-features --example compact_memory -- target/memory
target/release/examples/compact_memory --replay target/memory
```

Generation writes `compact-memory1.nbt`, `compact-memory8.nbt`, the matching
`.outputs.json` sidecars and `report.json`. The report records these physical
checks from the saved NBT in the project simulator.

| Width | Ordered (stored, incoming) pairs | Switch drives |
|---|---:|---:|
| 1 | 4 | 22 |
| 8 | 65,536 | 262,912 |

One uninterrupted run per width establishes each stored word in three
drives. For every incoming value it checks hold, opening the latch, changing
data while transparent, and closing the latch again. All output bits, lock
states, internal output pads and torch burnout are checked at each step. The
viewer protocol lets the simulator settle and then idles for 61 cycles after
each drive. Peak simulator event batches for both widths were 3 for hold, 12
for opening, 6 for transparent data changes and 7 for closing. These counts
exclude idle cycles and measure the simulator's work. They do not establish
a Minecraft clock rate.

A separate test replaces the byte's data levers with solid input pads and
attaches eight external repeater drivers and eight repeater receivers. It
writes every byte, closes the latch and drives the complement while closed,
allowing settling without extra idle cycles. These test components are
outside the reported cell cost. Another test disconnects a lock and requires
the checker to reject the zero state.

The storage contract covers settled, level-sensitive operation. It leaves
simultaneous data changes at closure and real-game timing unverified. A
multiword memory would also need address decoding and read selection.
