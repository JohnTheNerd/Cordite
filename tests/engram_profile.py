"""Offline tests for public warmup profiles."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from engram_profile import EOS, profile, signed


class Profile(unittest.TestCase):
    meta = ((1, 2, 3), list(range(0, 1616, 101)), [101] * 16)

    def test_boundaries(self):
        expected = sorted([101 * h + (19 ^ (2 * EOS) ^ (3 * EOS if h >= 8 else 0)) % 101
                           for h in range(16)])
        self.assertEqual(profile(self.meta, ["19", "19"], 128), expected)
        self.assertEqual(profile(self.meta, ["19"], 128), [])
        self.assertEqual(profile(self.meta, ["19", "19"], 2), expected[:2])

    def test_rank(self):
        self.assertEqual(profile(self.meta, ["19", "19", "20", "20", "20"], 1),
                         profile(self.meta, ["20", "20"], 1))

    def test_invalid(self):
        for line in ("-1", "248320", "secret", "1.5"):
            with self.assertRaises(ValueError):
                profile(self.meta, [line], 32)

    def test_signed(self):
        self.assertEqual(signed((1 << 64) - 1), -1)
        self.assertEqual(signed(1 << 63), -(1 << 63))
        self.assertEqual(signed((1 << 80) + 7), 7)


if __name__ == "__main__":
    unittest.main()
