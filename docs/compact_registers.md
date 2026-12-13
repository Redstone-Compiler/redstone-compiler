# Four 8-bit registers

[Open the register file in the NBT viewer](https://redstone-compiler.github.io/redstone-compiler/?example=compact-registers.nbt).

One eight-bit input bus writes any of four words. One independent read
address selects the byte on the eight output torches. Both address
decoders, all storage and the read multiplexer are physical blocks in
[the generated structure](../examples/compact_registers.rs).

| Pin | Meaning |
|---|---|
| `d_0` … `d_7` | Shared write data, bit 0 least significant |
| `wa_0`, `wa_1` | Write address, 0 through 3 |
| `ra_0`, `ra_1` | Read address, 0 through 3 |
| `we` | High opens the selected word, low holds all words |
| `q_0` … `q_7` | Active-high byte at the read address |

## Write and read

All four words start at zero. Let the circuit settle after each step.

1. With `we` off, set the write address and data.
2. Turn `we` on. The selected word now follows the data, including any
   changes while enabled. Reading this word shows the new data. Reading
   any other word still shows its stored byte.
3. Keep data and write address steady as you turn `we` off. Once settled
   you can change both without affecting storage.

For example, turn on `wa_1`, `d_0`, `d_2`, `d_5` and `d_7` to prepare
0xA5 for word 2. Enable writing. With both read address bits off, Q
still shows zero from word 0. Turn on `ra_1` to see 0xA5. Disable writing,
then clear the data levers. Q still shows 0xA5.

The read address may change independently. Keep the write address stable
while writing and keep data stable through enable transitions. Decoder
paths have different delays. Changing the write address while enabled
can modify multiple words.

## Layout

The footprint is 52 × 22, with four vertical layers in compiler coordinates.
The 4,576 positions contain 1,770 non-air blocks, including 13 levers,
353 repeaters, 467 dust, 52 torches and 885 solid blocks. These are
measured costs of a deterministic construction. It uses no solver and
makes no claim of optimality.

A bit column occupies four positions along X and a word repeats every
five along Y. The upper layer carries data and inverted read signals along
Y. The lower layer carries row controls along X. Adjacent parallel wires
stagger their dust and repeaters so the dust does not join. Each data tap
steps down one level to drive the input block of a storage repeater.

Each row combines address mismatches using dust for a required zero and a
torch for a required one. The write decoder adds an inverted enable. This
locks every storage repeater except those in the enabled word. The read
decoder drives one side of each read gate. A torch on that gate lights
only when the row matches and the stored bit is zero. The final torch
inverts the column signal to produce Q.

## Reproduce

Run from the repository root and use a fresh destination for generation.

```sh
cargo test --locked --release --no-default-features --example compact_registers
cargo compact-registers target/registers
cargo compact-registers --replay test/compact
```

Generation saves `compact-registers.nbt`, `compact-registers.outputs.json`
and `report.json`. Replay checks the complete saved NBT and pin map against
fresh construction. It simulates the saved structure from its exported
torch states, ignores the prior report and writes nothing.

The Rust simulator checks 12,800 drives in one uninterrupted session.
They cover all 8,192 switch settings, all 256 bytes at each write address,
reads from each address during writes and hold, and all 256 ordered changes
of the combined address bits while holding four distinct bytes. Every
drive checks all 32 stored values and lock states, all eight read outputs
and torch burnout. This covers the input space for these histories. Other
histories and transient output values remain unverified.

The simulator settles each drive, then idles for 61 cycles as in the
manual viewer. Peak event batches were 123 during hold, 113 when opening,
92 while transparent and 85 when closing. These measure simulation work
and do not establish a Minecraft clock rate.

The tests also repeat the full sequence with all 13 inputs driven through
repeaters and eight repeater receivers attached beyond the output torches.
The harness is excluded from the size totals. Two fault tests disconnect
a storage lock and a read gate to check that both errors are detected.
