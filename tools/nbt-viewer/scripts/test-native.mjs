// Probe the published NBT through the same switch API as the viewer.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { initSync, NbtSimulator } from '../public/wasm/nbt-sim/nbt_sim_wasm.js';

const read = path => readFileSync(new URL(path, import.meta.url));
const manifest = JSON.parse(read('../public/examples/manifest.json'));
initSync({ module: read('../public/wasm/nbt-sim/nbt_sim_wasm_bg.wasm') });

const add = (a, b, cin) => ({ sum: (a + b + cin) % 2, carry: (a + b + cin) >> 1 });
const wordInputs = ['a', 'b'].flatMap(p => Array.from({ length: 4 }, (_, i) => p + '_' + i));
function addWord(...bits) {
  const operand = offset => bits.slice(offset, offset + 4).reduce((n, b, i) => n + (b << i), 0);
  const sum = operand(0) + operand(4);
  return Object.fromEntries(Array.from({ length: 5 }, (_, i) => ['sum_' + i, (sum >> i) & 1]));
}

const cells = [
  ['adder4', 212, wordInputs, addWord],
  ['adder4-opposite', 351, wordInputs, addWord],
  ['inverter', 3, ['a'], a => ({ y: 1 - a })],
  ['nor2', 4, ['a', 'b'], (a, b) => ({ y: 1 - (a | b) })],
  ['or2', 4, ['a', 'b'], (a, b) => ({ y: a | b })],
  ['and2', 9, ['a', 'b'], (a, b) => ({ y: a & b })],
  ['nand2', 8, ['a', 'b'], (a, b) => ({ y: 1 - (a & b) })],
  ['xor2', 14, ['a', 'b'], (a, b) => ({ y: a ^ b })],
  ['half-adder', 15, ['a', 'b'], (a, b) => ({ sum: (a + b) % 2, carry: (a + b) >> 1 })],
  ['full-adder', 38, ['a', 'b', 'cin'], add],
  ['full-adder-4x5x6', 45, ['a', 'b', 'cin'], add],
  ['full-adder-6x4x5', 36, ['a', 'b', 'cin'], add],
  ['mux', 14, ['a', 'b', 's'], (a, b, s) => ({ y: s ? b : a })],
];

for (const [name, count, names, expected] of cells) {
  test(`native ${name} uses ${count} blocks and matches its truth table`, () => {
    const base = `native-${name}`;
    const entry = manifest.find(e => e.name === `${base}.nbt`);
    const bytes = read(`../public/${entry.path}`);
    const pins = read(`../public/${entry.outputsPath}`);
    assert.deepEqual(bytes, read(`../../../test/${base}.nbt`));
    assert.deepEqual(pins, read(`../../../test/${base}.outputs.json`));
    const { inputs, outputs } = JSON.parse(pins);
    assert.deepEqual(inputs.map(p => p.name).sort(), names);
    const sim = NbtSimulator.with_trace(bytes, false);
    try {
      for (let q = 0; q < (1 << names.length); q++) {
        const bits = names.map((_, i) => (q >> i) & 1);
        const state = sim.set_switches(inputs.map(p => [p.position, Boolean(bits[names.indexOf(p.name)])]));
        assert.equal(state.blocks.length, count);
        const actual = {};
        for (const { name, position: [x, y, z] } of outputs) {
          const block = state.blocks.find(b => b.pos.join() === [y, z, x].join());
          const props = state.palette[block.state].Properties;
          actual[name] = Number(props.lit === 'true' || Number(props.power) > 0);
        }
        assert.deepEqual(actual, expected(...bits), `inputs ${bits}`);
      }
    } finally {
      sim.free();
    }
  });
}
