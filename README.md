# Redstone Compiler Project

A constraint-based compiler for Minecraft Redstone circuits, combining logic synthesis, physical design, direct search, SAT-based search, and formal verification in Lean 4.

This project explores Minecraft Redstone as a computational substrate for compiler optimization, circuit synthesis, and formally grounded physical design.

[Explore the Formalization](https://redstone-compiler.github.io/redstone-compiler/formal/)

## Whole four-bit adder

[Open the 351-block adder with aligned ports](https://redstone-compiler.github.io/redstone-compiler/?example=native-adder4-opposite.nbt).
Add `--opposite` to the command below to place two rows of inputs on one end
and one row of outputs on the other. The check also drives and reads the ports
through external repeaters on a copy of the circuit.

[Open the 212-block adder](https://redstone-compiler.github.io/redstone-compiler/?example=native-adder4.nbt).
The [joint search](docs/joint_adder4.md) places all eight inputs and 36 logic nodes
together from RTL, with free pins and no saved cells. Run
`cargo spec-adder4 examples/support/rtl/adder4.v target/joint4` after building the two Lean checkers.

## Automatic RTL mapping

Build an NBT directly from Verilog with `cargo auto-rtl test/alu_display/alu8.v target/auto-byte`.
The [mapping guide](docs/auto_rtl.md) explains the logic rewrites, physical
search, delay scheduling and independent Lean equivalence check.
For [unsigned addition](docs/spec_carry.md), `cargo auto-rtl test/auto/adder8.v target/byte`
combines Spec search with saved carry cells and checks all 65,536 input pairs.
For level-sensitive storage use `cargo auto-storage examples/support/rtl/storage.v target/slots`.

Inspect the generated [ALU](https://redstone-compiler.github.io/redstone-compiler/?example=auto-alu8.nbt),
[adder](https://redstone-compiler.github.io/redstone-compiler/?example=auto-adder8.nbt),
[decoder](https://redstone-compiler.github.io/redstone-compiler/?example=auto-decoder.nbt)
and [registers](https://redstone-compiler.github.io/redstone-compiler/?example=auto-storage.nbt)
in the NBT viewer.

## Hand-designed datapath examples

Open a structure in the viewer or replay its saved NBT and pins from the repository root. Each example is a separate circuit.

| Viewer | Non-air blocks | Layout | Check |
| --- | ---: | --- | --- |
| [Stacked 8-bit ALU](https://redstone-compiler.github.io/redstone-compiler/?example=stacked-alu8.nbt) | 8,856 | [Shared opcode towers](docs/stacked_alu.md) | `cargo stacked-alu --replay test/compact` |
| [Flat 8-bit ALU](https://redstone-compiler.github.io/redstone-compiler/?example=compact-alu8.nbt) | 24,539 | [Shared arithmetic and logic](docs/compact_alu.md) | `cargo compact-alu --replay test/compact` |
| [Four 8-bit registers](https://redstone-compiler.github.io/redstone-compiler/?example=compact-registers.nbt) | 1,770 | [Independent read and write addresses](docs/compact_registers.md) | `cargo compact-registers --replay test/compact` |
| [8-bit memory](https://redstone-compiler.github.io/redstone-compiler/?example=compact-memory8.nbt) | 73 | [Shared write enable](docs/compact_memory.md) | `cargo compact-memory --replay test/compact` |

## Direct synthesis with Lean certificates

From the repository root, use a new output directory for each run.

```sh
(cd formal && lake build anytime-check)
cargo spec-search half_adder --profile prove --time 60s
cargo spec-search full_adder --profile prove --time 60s
```

[Spec search](docs/spec_search.md) synthesizes small circuits from truth tables, checks the resulting NBT by simulation and emits a certificate for Lean. The alias disables default features, excluding CaDiCaL and rsdsl. Use `cargo test-spec` for this engine's tests. The legacy `exact` placer is the Φ SAT backend and remains enabled in default builds for existing callers.

The [27-case benchmark](tools/spec_search/README.md) checks bounds, pin contracts and exported worlds. For [larger RTL designs](docs/spec_large.md), run `cargo spec-large adder8 target/adder8`, `cargo spec-large decoder target/decoder` or `cargo spec-large alu8 target/alu8`. These use a deterministic matrix and report functional coverage separately from optimality.

## Compiler Architecture

```text
HDL / Boolean Logic
        ↓
Logic Synthesis
        ↓
Clustering & Logic Graph
        ↓
Placement & Routing
        ↓
Physical World & Simulation
        ↓
Minecraft NBT
```

## Key Features

- **Logic Synthesis** — Transformation of logical circuits into Redstone-compatible representations.
- **Physical Design** — Three-dimensional placement and routing under Redstone-specific physical constraints.
- **Constraint-Based Search** — SAT-based exact placement alongside heuristic search algorithms.
- **Simulation** — Validation of generated circuits against executable Redstone semantics.
- **Formal Verification** — Machine-checked reasoning about physical semantics, constraint encodings, pruning rules, and circuit certificates using Lean 4.

## Formal Methods

The project investigates a bottom-up approach to formal compiler development:

```text
Physical Semantics
        ↓
Derived Properties
        ↓
Constraint Encoding
        ↓
Feasibility & Solution Preservation
        ↓
Search & Optimization
```

The goal is to establish a mathematically grounded feasibility model upon which search algorithms and optimization strategies can evolve independently.

The formalization currently includes:

- Executable Redstone semantics.
- Machine-checked physical properties.
- Proofs and counterexamples for solution-preserving constraints.
- Constraint encoding lemmas.
- A formally verified certificate checker for settled states.
- Differential testing between Lean semantics and the Rust simulator.

The long-term research direction is to develop a formally grounded anytime optimizing compiler.

Full end-to-end correctness with respect to Minecraft is not yet established.

## Documentation

- [SAT-based Exact Placer](docs/exact_local_placer.md)
- [Constraint Formulation](docs/exact_placer_constraint_formula.md)
- [Formal Verification](docs/lean_exact_placer_verification.md)
- [Certificate Checker](docs/lean_certificate_checker.md)
- [Interactive Theorem Dependency Graph](https://redstone-compiler.github.io/redstone-compiler/formal/)

## Development

This project is under active development and serves as an experimental platform for compiler architecture, formal methods, and combinatorial optimization.

**Languages:** Rust, Lean 4
