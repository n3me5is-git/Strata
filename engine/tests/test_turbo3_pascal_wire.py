"""Host oracle for the Prism/Buun Turbo3 Pascal KV layout.

The signs, quantizer and wire layout follow the MIT-licensed Pascal kernel
in joris-sta/llama-cpp-pascal as used by the Pascal PrismML fork. This file
does not participate in inference. It supplies test vectors for CUDA ports.
"""

import math
import random
import struct
import unittest
from bisect import bisect_right


GROUP = 128
BLOCK = 32
CENTROIDS = (-.190685, -.117832, -.065717, -.021460, .021460, .065717, .117832, .190685)
THRESHOLDS = (-.154259, -.091775, -.043589, 0., .043589, .091775, .154259)
SIGNS_IN = bytes.fromhex("59036ae44959f842bb3bc6a4a950f249")
SIGNS_OUT = bytes.fromhex("90eeac16dc8f623f7a35a5b76265a5be")
WIRE_BLOCK = struct.Struct("<e8s4s")


def signed(values, mask):
    return [(-value if mask[i // 8] >> (i % 8) & 1 else value)
            for i, value in enumerate(values)]


def rotate(values, *, inverse=False):
    if len(values) != GROUP:
        raise ValueError(f"expected a group of {GROUP} coefficients")
    first, last = (SIGNS_OUT, SIGNS_IN) if inverse else (SIGNS_IN, SIGNS_OUT)
    work = signed(values, first)
    for level in range(7):
        half = 1 << level
        for offset in range(0, GROUP, half * 2):
            for j in range(offset, offset + half):
                low, high = work[j], work[j + half]
                work[j], work[j + half] = low + high, low - high
    return signed([value / math.sqrt(GROUP) for value in work], last)


def pack_group(row):
    norm = math.sqrt(sum(value * value for value in row))
    unit = [value / norm if norm > 1e-10 else 0. for value in row]
    codes = [bisect_right(THRESHOLDS, value) for value in rotate(unit)]
    scale = norm / math.sqrt(sum(CENTROIDS[code] ** 2 for code in codes))
    blocks = []
    for start in range(0, GROUP, BLOCK):
        block = codes[start:start + BLOCK]
        lo = bytes(sum((block[i + j] & 3) << (j * 2) for j in range(4))
                   for i in range(0, BLOCK, 4))
        hi = bytes(sum((block[i + j] >> 2) << j for j in range(8))
                   for i in range(0, BLOCK, 8))
        blocks.append(WIRE_BLOCK.pack(scale, lo, hi))
    return b"".join(blocks)


def unpack_rotated(wire):
    if len(wire) != GROUP // BLOCK * WIRE_BLOCK.size:
        raise ValueError("invalid Turbo3 group size")
    result = []
    for scale, lo, hi in WIRE_BLOCK.iter_unpack(wire):
        for i in range(BLOCK):
            low_bits = (lo[i // 4] >> (i % 4 * 2)) & 3
            high_bit = (hi[i // 8] >> (i % 8)) & 1
            result.append(scale * CENTROIDS[low_bits | (high_bit << 2)])
    return result


class Turbo3WireTest(unittest.TestCase):
    def test_wire_bit_order(self):
        block = b"\x00\x40" + bytes([0xe4] * 8 + [0xf0] * 4)
        wire = block * 4
        self.assertEqual(len(wire), 56)
        self.assertEqual(unpack_rotated(wire), [2 * c for c in CENTROIDS] * 16)

    def test_rotation_and_quantization(self):
        rng = random.Random(61)
        key = [rng.gauss(0, 1) for _ in range(GROUP)]
        query = [rng.gauss(0, 1) for _ in range(GROUP)]
        dot = lambda a, b: sum(v * w for v, w in zip(a, b))
        rotated = rotate(key)
        self.assertAlmostEqual(dot(key, query), dot(rotated, rotate(query)), places=12)
        restored = rotate(unpack_rotated(pack_group(key)), inverse=True)
        relative_rms = math.sqrt(sum((a - b) ** 2 for a, b in zip(restored, key)) / dot(key, key))
        self.assertLess(relative_rms, 0.25)
        self.assertAlmostEqual(math.sqrt(dot(restored, restored) / dot(key, key)), 1.0, places=3)

    def test_zero_and_shape_validation(self):
        self.assertEqual(unpack_rotated(pack_group([0.] * GROUP)), [0.] * GROUP)
        with self.assertRaises(ValueError):
            pack_group([0.] * (GROUP - 1))
        with self.assertRaises(ValueError):
            unpack_rotated(b"\x00" * 55)


if __name__ == "__main__":
    unittest.main()
