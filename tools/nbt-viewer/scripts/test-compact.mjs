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

test('compact 1-bit ALU covers every operand and opcode including flags', () => {
  driveAlu('compact-alu1', 1, Array.from({ length: 32 }, (_, q) => q));
});

test('compact 8-bit ALU handles all operations and simultaneous changes', () => {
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
  driveAlu('compact-alu8', 8, vectors);
});
