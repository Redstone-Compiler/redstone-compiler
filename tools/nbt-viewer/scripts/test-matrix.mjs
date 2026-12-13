// Exercise the exported, settled structures through the viewer's switch API.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { initSync, NbtSimulator } from '../public/wasm/nbt-sim/nbt_sim_wasm.js';

const read = path => readFileSync(new URL(path, import.meta.url));
const manifest = JSON.parse(read('../public/examples/manifest.json'));
initSync({ module: read('../public/wasm/nbt-sim/nbt_sim_wasm_bg.wasm') });

function driveMatrix(name, count, vectors, expected) {
  const base = `matrix-${name}`;
  const entry = manifest.find(e => e.name === `${base}.nbt`);
  const pins = JSON.parse(read(`../public/${entry.outputsPath}`));
  const sim = NbtSimulator.with_trace(read(`../public/${entry.path}`), false);
  try {
    for (const q of vectors) {
      const state = sim.set_switches(pins.inputs.map(({position}, bit) => [position, !!(q >> bit & 1)]));
      assert.equal(state.blocks.length, count);
      const byPosition = new Map(state.blocks.map(b => [b.pos.join(), b.state]));
      const values = {};
      for (const {name, position: [x,y,z]} of pins.outputs) {
        const props = state.palette[byPosition.get([y,z,x].join())].Properties;
        values[name] = Number(props.lit === 'true' || Number(props.power) > 0);
      }
      assert.deepEqual(values, expected(q), `${base} input ${q}`);
    }
  } finally {
    sim.free();
  }
}

function bus(name, bits, value) {
  return Object.fromEntries(Array.from({length: bits}, (_, i) => [`${name}_${i}`, value >> i & 1]));
}

test('matrix adder carries through all eight slices', () => {
  driveMatrix('adder8', 9048, [0, 1, 257, 511, 65535, 0], q =>
    bus('sum', 9, (q & 255) + (q >> 8)));
});

test('matrix decoder lights the expected segments and blanks invalid digits', () => {
  const digits = [63, 6, 91, 79, 102, 109, 125, 7, 127, 111];
  driveMatrix('decoder', 3216, Array.from({length: 16}, (_, i) => i), q =>
    bus('seg', 7, digits[q] ?? 0));
});

test('matrix ALU replays simultaneous switch changes', () => {
  driveMatrix('alu8', 120277, [0, 524287, 21930, 0, 511, 65536 + 1], q => {
    const a = q & 255, b = q >> 8 & 255, op = q >> 16;
    const y = [a + b, a - b, a & b, a | b, a ^ b, a, a << 1, a >> 1][op] & 255;
    const c = [a + b > 255, a >= b, 0, 0, 0, 0, a >> 7, a & 1][op];
    const v = op < 2 && (((a ^ y) & (a ^ b ^ (op === 0 ? 255 : 0))) & 128) !== 0;
    return {...bus('y', 8, y), c: Number(c), n: y >> 7, v: Number(v), z: Number(y === 0)};
  });
});
