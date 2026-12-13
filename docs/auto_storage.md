# Map Verilog latches to NBT

[auto_storage](../examples/auto_storage.rs) infers active-high, level-sensitive
storage from a flat Verilog module. It assigns physical rows and data tracks
from the inferred connections. The module name, port names and bus widths
do not select a design. No SAT solver or prebuilt NBT is used.

Run these commands from the repository root with a fresh destination directory.

```sh
cargo test --release --locked --no-default-features --example auto_storage
cargo auto-storage examples/support/rtl/storage.v target/storage
cargo auto-storage examples/support/rtl/storage.v target/storage --replay
```

The example [storage.v](../examples/support/rtl/storage.v) writes two
eight-bit words from one shared byte bus. Generation writes `circuit.nbt`,
`circuit.outputs.json` and `report.json`. Replay compares the saved
structure and pin metadata against the source, then simulates the saved
NBT without modifying the directory.

## Supported RTL

Use one module with a non-ANSI port list, unsigned input ports and
`output reg` ports. Each output has one process of this form.

```verilog
module sample(saved, payload, write);
  output reg [4:0] saved;
  input [4:0] payload;
  input write;
  always @(*) begin
    if (write) begin
      saved <= payload;
    end
  end
endmodule
```

Data and output widths must match. The compiler accepts scalars and packed
`[N-1:0]` buses up to 128 bits per port. This mapper limits the sum of
output widths to 256 bits. Each input serves as data or as a scalar
enable. Multiple processes may share either input. Each data and enable
pair must be unique. All declarations must be used ports. The sidecar
keeps port order within each direction. Buses wider than one bit use
little-endian names such as `payload_0`. Ambiguous flattened names fail.

The [frontend](../examples/support/storage_rtl.rs) calls the existing
Verilog parser, RTL elaborator and synthesizer. It accepts only
`SynthCell::DLatch` with direct port connections. Edge-triggered
flip-flops, internal logic, continuous assignments, instances, explicit
resets, address decoders and read multiplexers are outside this subset.
Each output is directly visible. For a separate fixed example with
binary addresses, see [compact registers](compact_registers.md).

## Operation

The NBT starts with all levers off and all stored bits zero. This chooses
an initial state for the simulator. The source RTL itself leaves unwritten
storage unspecified.

Set data with the enable off, wait for settling, then enable writing. While
enabled, that output follows the data. Keep data steady when switching
the enable. After disabling and settling, further data changes leave the
stored word intact. Independent enables can be high together.

For the included module, set `bus_0` and turn `put_a` on and off.
Then clear `bus_0`, set `bus_1` and turn `put_b` on. Once settled,
`first` reads 1 and `second` reads 2.

## Placement and checks

The [placer](../examples/support/storage_place.rs) allocates one inverted
lock rail per enable. Each storage repeater takes data from the side of
a shared track or a private lever. Its side-lock repeater receives the rail.
The output metadata marks the storage repeater. A solid pad immediately
along positive X carries the same value.

Shared data wires run above the rails between their first and last taps.
Non-overlapping spans reuse columns. Private inputs can fill unused sites
under through wires. For designs without shared data, the placer compares
the footprints of straight rows and rows folded around each lock rail.

| Input design | X × Y × Z | Non-air blocks | Switch drives |
|---|---:|---:|---:|
| One private eight-bit word | 13 × 5 × 2 | 81 | 2,048 |
| Two words sharing one byte, `storage.v` | 26 × 7 × 4 | 310 | 4,096 |

The Rust simulator begins with the saved torch states and checks the
locks, outputs, solid output pads and torch burnout against the inferred
latches. Each cycle stages data with all enables low, applies the requested
enables, complements the data and closes all latches. Each drive settles
and idles for 61 simulator cycles. Up to 12 input bits, the cycles cover
all switch settings. Larger cases use walking bits and individual enable
tests. These checks cover selected histories and settled values. They do
not prove all sequential traces, timing in Minecraft or optimal placement.
