import test from 'node:test';
import { bus, drive, driveAlu, names } from './switch-probes.mjs';

test('matrix adder carries through all eight slices', () => {
  const inputs = [...names('a', 8), ...names('b', 8)];
  drive('matrix-adder8', inputs, [0, 1, 257, 511, 65535, 0],
    q => bus('sum', 9, (q & 255) + (q >> 8)), { blocks: 9048 });
});

test('matrix decoder lights the expected segments and blanks invalid digits', () => {
  const digits = [63, 6, 91, 79, 102, 109, 125, 7, 127, 111];
  drive('matrix-decoder', names('digit', 4), Array.from({ length: 16 }, (_, i) => i),
    q => bus('seg', 7, digits[q] ?? 0), { blocks: 3216 });
});

test('matrix ALU replays simultaneous switch changes', () => {
  driveAlu('matrix-alu8', 8, [0, 524287, 21930, 0, 511, 65536 + 1], 120277);
});
