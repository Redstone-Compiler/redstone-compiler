// Probe the published examples through the same switch API as the viewer.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { initSync, NbtSimulator } from '../public/wasm/nbt-sim/nbt_sim_wasm.js';

const read = path => readFileSync(new URL(path, import.meta.url));
const manifest = JSON.parse(read('../public/examples/manifest.json'));
initSync({ module: read('../public/wasm/nbt-sim/nbt_sim_wasm_bg.wasm') });

export function names(bus, width) {
  return Array.from({ length: width }, (_, i) => `${bus}_${i}`);
}

export function bus(name, width, value) {
  return Object.fromEntries(names(name, width).map((pin, i) => [pin, (value >> i) & 1]));
}

// Pack by signal name, independently of the order in the JSON sidecar.
// Keep one simulator alive through the entire walk, including memory holds.
export function drive(base, inputs, vectors, expected, { blocks, locked } = {}) {
  const entry = manifest.find(e => e.name === `${base}.nbt`);
  assert.equal(entry?.kind, 'nbt', base);
  const pins = JSON.parse(read(`../public/${entry.outputsPath}`));
  assert.deepEqual(pins.inputs.map(p => p.name).sort(), [...inputs].sort());
  assert.equal(new Set(pins.outputs.map(p => p.name)).size, pins.outputs.length);
  const sim = NbtSimulator.with_trace(read(`../public/${entry.path}`), false);
  try {
    assert.equal(sim.switches().length, inputs.length);
    for (const q of vectors) {
      const state = sim.set_switches(pins.inputs.map(({ name, position }) =>
        [position, Boolean((q >> inputs.indexOf(name)) & 1)]));
      if (blocks !== undefined) assert.equal(state.blocks.length, blocks);
      const byPosition = new Map(state.blocks.map(b => [b.pos.join(), b.state]));
      const values = {};
      for (const { name, position: [x, y, z] } of pins.outputs) {
        // Compiler Z maps to the vertical axis in the NBT.
        const block = state.palette[byPosition.get([y, z, x].join())];
        const props = block?.Properties;
        const label = `${base} input ${q} pin ${name}`;
        if (locked) {
          assert.equal(block?.Name, 'minecraft:repeater', label);
          assert.equal(props.locked, String(locked(q)), label);
        }
        const signal = props?.lit ?? props?.powered ?? props?.power;
        assert.ok(signal !== undefined, label);
        values[name] = Number(signal === 'true' || Number(signal) > 0);
      }
      assert.deepEqual(values, expected(q), `${base} input ${q}`);
    }
  } finally {
    sim.free();
  }
}

export function driveAlu(base, width, vectors, blocks) {
  const mask = (1 << width) - 1;
  const sign = 1 << (width - 1);
  const signed = x => (x ^ sign) - sign;
  const inputs = [...names('a', width), ...names('b', width), ...names('op', 3)];
  drive(base, inputs, vectors, q => {
    const a = q & mask, b = (q >> width) & mask, op = q >> (2 * width);
    const y = [a + b, a - b, a & b, a | b, a ^ b, a, a << 1, a >> 1][op] & mask;
    const c = [a + b > mask, a >= b, 0, 0, 0, 0, a >> (width - 1), a & 1][op];
    const wide = op === 0 ? signed(a) + signed(b) : signed(a) - signed(b);
    const v = op < 2 && (wide < -sign || wide >= sign);
    return {
      ...bus('y', width, y),
      c: Number(c), n: y >> (width - 1), v: Number(v), z: Number(y === 0),
    };
  }, { blocks });
}
