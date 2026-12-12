// Run after prepare:examples and build:wasm with node --test scripts/test-exact-chain.mjs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { NbtFile } from 'deepslate/nbt';
import { initSync, NbtSimulator } from '../public/wasm/nbt-sim/nbt_sim_wasm.js';

const read = path => readFileSync(new URL(path, import.meta.url));
const manifest = JSON.parse(read('../public/examples/manifest.json'));
initSync({ module: read('../public/wasm/nbt-sim/nbt_sim_wasm_bg.wasm') });

for (const width of [2, 4, 8]) {
  test(`${width}-bit exact chain example exposes working switches and sum probes`, () => {
    const base = `alu-display-adder${width}-exact-chain`;
    const example = manifest.find(e => e.name === `${base}.nbt`);
    assert.equal(example?.kind, 'nbt');
    const bytes = read(`../public/${example.path}`);
    const pins = read(`../public/${example.outputsPath}`);
    assert.deepEqual(bytes, read(`../../../test/alu_display/nbt/${base}.nbt`));
    assert.deepEqual(pins, read(`../../../test/alu_display/nbt/${base}.outputs.json`));
    const { inputs, outputs } = JSON.parse(pins);
    const names = (bus, count) => Array.from({ length: count }, (_, bit) => `${bus}_${bit}`);
    assert.deepEqual(inputs.map(pin => pin.name).sort(), [...names('a', width), ...names('b', width)]);
    assert.deepEqual(outputs.map(pin => pin.name).sort(), names('sum', width + 1));
    const root = NbtFile.read(bytes).root.toSimplifiedJson();
    const probes = outputs.map(({ name, position: [x, y, z] }) => {
      // The compiler's Z is the viewer's vertical axis.
      const matches = block => block.pos.join() === [y, z, x].join();
      assert.ok(root.blocks.some(matches), name);
      return { name, matches };
    });
    const sim = NbtSimulator.with_trace(bytes, false);
    try {
      const max = (1 << width) - 1;
      // UI All On/Off originally toggled every lever in NBT order.
      // In particular the switch after the first full bus propagates
      // carry through the entire 8-bit circuit.
      for (const on of [true, false]) {
        for (const block of root.blocks) {
          if (root.palette[block.state].Name !== 'minecraft:lever') continue;
          const [y, z, x] = block.pos;
          sim.toggle_switch(x, y, z, on);
        }
      }
      assert.throws(() => sim.set_switches([[inputs[0].position, true], [inputs[0].position, false]]));
      assert.throws(() => sim.set_switches([[[999, 0, 0], true]]));
      assert.ok(sim.switches().every(sw => !sw.is_on));
      const singles = Array.from({ length: width }, (_, bit) => [[1 << bit, 0], [0, 1 << bit]]).flat();
      for (const [a, b] of [[0, 0], ...singles, [max, max], [0, 0], [1, 1], [max, 1], [max, max], [0, max], [0, 0]]) {
        const state = sim.set_switches(inputs.map(({ name, position }) => {
          const [bus, bit] = name.split('_');
          return [position, Boolean(((bus === 'a' ? a : b) >> bit) & 1)];
        }));
        let sum = 0;
        for (const { name, matches } of probes) {
          const block = state.blocks.find(matches);
          const lit = state.palette[block.state].Properties.lit;
          assert.ok(lit === 'true' || lit === 'false', name);
          if (lit === 'true') sum |= 1 << Number(name.split('_')[1]);
        }
        assert.equal(sum, a + b, `${a} + ${b}`);
      }
    } finally {
      sim.free();
    }
  });
}
