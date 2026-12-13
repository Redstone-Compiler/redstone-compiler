import test from 'node:test';
import { bus, drive, driveAlu, names } from './switch-probes.mjs';

test('RTL adder propagates carry across the byte', () => {
  const inputs = [...names('a', 8), ...names('b', 8)];
  drive('auto-adder8', inputs, [0, 0xffff, 0x01ff, 0xff01, 0x55aa, 0x7f01,
    // Carry transitions from the saved adder regression suite.
    0x3c3f, 0xa25d, 0x3bbb, 0xbf4b, 0xfff4, 0xafde, 0xf8fc, 0x7f8b, 0],
    q => bus('sum', 9, (q & 255) + (q >> 8)), { blocks: 1078 });
});

test('RTL decoder blanks all six invalid inputs', () => {
  const digits = [63, 6, 91, 79, 102, 109, 125, 7, 127, 111];
  drive('auto-decoder', names('digit', 4), Array.from({ length: 16 }, (_, i) => i),
    q => bus('seg', 7, digits[q] ?? 0), { blocks: 1271 });
});

test('RTL ALU handles simultaneous changes and flag regressions', () => {
  driveAlu('auto-alu8', 8, [
    0, 524287, 21930, 207118, 48742, 32767, 98304, 458511, 65776,
    // Earlier uniform-delay layouts burnt out on these input pairs.
    392958, 65281, 254, 196359, 327928,
    0x01ff, 0x017f, 0x10000, 0x10180,
    ...Array.from({ length: 8 }, (_, i) => (i << 16) | 0x5581),
  ], 23327);
});

test('Verilog latch banks write separately and simultaneously', () => {
  const inputs = [...names('bus', 8), 'put_a', 'put_b'];
  let a = 0, b = 0;
  const vectors = [];
  for (const [address, data] of [[1, 0x55], [2, 0xaa], [3, 0x80], [1, 0x01]]) {
    const enable = address << 8;
    vectors.push(data, enable | data, enable | (data ^ 255), data ^ 255, 0);
  }
  drive('auto-storage', inputs, vectors, q => {
    if (q & 256) a = q & 255;
    if (q & 512) b = q & 255;
    return { ...bus('first', 8, a), ...bus('second', 8, b) };
  }, { blocks: 310 });
});
