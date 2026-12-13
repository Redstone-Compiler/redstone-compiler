import test from 'node:test';
import { bus, drive, driveAlu, names } from './switch-probes.mjs';

for (const width of [1, 8]) {
  test(`compact ${width}-bit memory writes, tracks data and holds with WE low`, () => {
    const we = 1 << width;
    const mask = we - 1;
    const vectors = [0];
    const words = [mask, 0, 0x55 & mask, 0xaa & mask];
    for (let bit = 0; bit < width; bit++) words.push(1 << bit);
    for (const word of words) {
      // Stage D, open the latch, toggle D twice, close it with D stable,
      // then drive the opposite value while every stored bit is locked.
      const opposite = mask ^ word;
      vectors.push(word, we | word, we | opposite, we | word, word, opposite);
    }
    let stored = 0;
    drive(`compact-memory${width}`, [...names('d', width), 'we'], vectors, q => {
      if (q & we) stored = q & mask;
      return bus('q', width, stored);
    }, { locked: q => !(q & we) });
  });
}

test('4×8 register file isolates writes and reads every address pair', () => {
  const inputs = [...names('d', 8), ...names('wa', 2), ...names('ra', 2), 'we'];
  const we = 1 << 12;
  const vectors = [];
  const sample = (data, wa, ra, write = false) =>
    vectors.push(data | (wa << 8) | (ra << 10) | (write ? we : 0));

  for (let ra = 0; ra < 4; ra++) sample(0xff, ra, ra);
  // Fill all four words with distinct patterns, then overwrite each in turn.
  // Change WA only while locked. Keep D stable at both WE transitions.
  for (const words of [[0x01, 0x24, 0x5a, 0x80], [0xfe, 0xdb, 0xa5, 0x7f]]) {
    for (const [wa, word] of words.entries()) {
      const opposite = word ^ 0xff;
      sample(opposite, wa, wa);
      sample(opposite, wa, wa, true);
      sample(word, wa, wa, true);
      for (let ra = 0; ra < 4; ra++) sample(word, wa, ra, true);
      sample(word, wa, 3);
      // Flip both addresses and the data bus with WE low, then read back
      // every word to catch a stray write or a stale read selection.
      sample(opposite, wa ^ 3, 0);
      for (let ra = 0; ra < 4; ra++) sample(opposite, wa, ra);
    }
  }

  const registers = new Uint8Array(4);
  drive('compact-registers', inputs, vectors, q => {
    if (q & we) registers[(q >> 8) & 3] = q & 0xff;
    return bus('q', 8, registers[(q >> 10) & 3]);
  }, { blocks: 1770 });
});

test('compact 1-bit ALU covers every operand and opcode including flags', () => {
  driveAlu('compact-alu1', 1, Array.from({ length: 32 }, (_, q) => q));
});

for (const [name, blocks] of [['compact-alu8', 24539], ['stacked-alu8', 8856]]) {
  test(`${name} handles all operations and simultaneous changes`, () => {
    const vectors = [
      // Two walks that caused torch burnout in earlier ALU layouts.
      0, 524287, 21930, 207118, 48742,
      // Counterexamples from discarded compact layouts.
      194498, 129511, 358813, 203978, 371608, 136955,
      359555, 226716, 187940, 299075, 507039, 47974, 392705, 511,
      // Carry, signed overflow, no borrow, signed overflow on subtraction.
      0x001ff, 0x0017f, 0x10000, 0x10180,
    ];
    for (let op = 0; op < 8; op++) vectors.push((op << 16) | 0x5a83);
    // Fast repeaters in the prototype burnt out the zero flag on this transition.
    if (name === 'stacked-alu8') {
      vectors.push(32767, 98304, 458511, 65776);
      // Long ripple near the viewer's interactive cycle limit.
      vectors.push(327423, 196352);
    }
    driveAlu(name, 8, vectors, blocks);
  });
}
